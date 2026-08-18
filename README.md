# Constitutional Reference

A retrieval-augmented question answering system over the **Constitution of the
United States** and the **Constitution of India**, scoped to rights, duties and
the structure of government.

Every answer cites the exact provision, tags the jurisdiction it came from, and
says plainly when the documents do not contain the answer. Citations are built
from chunk metadata in code, never written by the language model.

This is legal **information**, not legal advice.

---

## Results

Measured on a 60-question evaluation set covering five categories. Reproducible
with `python rag/evaluate.py`.

### 1. Retrieval — did the right provision come back?

Recall over the provisions that should have been retrieved. Cross-jurisdiction
questions expect one provision per country, so returning only the Indian half
scores 0.5.

| category | questions | recall |
|---|---|---|
| United States | 12 | **1.00** |
| India | 12 | **1.00** |
| Both jurisdictions | 15 | 0.93 |
| **Overall** | | **0.975** — 0.988 with reranking |

### 2. Generation — is the answer grounded and cited?

Judged by a separate model call that sees only the question, the excerpts and
the answer. A claim that is true but absent from the excerpts counts as
unsupported, because the system had no basis for it.

| check | score |
|---|---|
| supported by the excerpts | **37/37** |
| answers the question | **37/37** |
| claims carry citations | **37/37** |

### 3. Refusal — does it know what it does not know?

| category | refused |
|---|---|
| out of scope (pasta recipes, football, quicksort) | **10/10** |
| right subject, genuinely absent from these documents | **10/10** |
| answerable questions wrongly refused | **0** |

The second row is the hard one. Those questions score **0.639–0.753** on
similarity, overlapping the range of genuine questions, so no threshold can
separate them. All ten were caught by the model reading the retrieved text and
reporting that it did not contain the answer.

---

## Architecture

### Ingestion — run once

```mermaid
flowchart LR
  A["India PDF<br/>268pp, marginal notes"] -->|pdfplumber<br/>word coords + font size| B["extract_india.py"]
  C["US PDF<br/>19pp, two columns"] -->|pypdf<br/>correct column order| D["extract_us.py"]
  B --> E["india.json<br/>467 records"]
  D --> F["us.json<br/>97 records"]
  E --> G["build_index.py"]
  F --> G
  G -->|bge-small-en-v1.5<br/>384 dims, normalised| H[("Chroma<br/>HNSW · cosine<br/>564 vectors")]
```

Two different libraries, for a measured reason. The India document is single
column with notes in the outer margin, so it needs word coordinates and font
sizes. The US document is two column, and pdfplumber interleaves the columns
while pypdf reads them in order.

### Query — per question

```mermaid
flowchart TD
  Q["question"] --> RW{"history?"}
  RW -->|no| EMB["embed"]
  RW -->|yes| REWRITE["rewrite as a<br/>standalone question"] --> EMB
  EMB --> RET["retrieve per country,<br/>then merge"]
  RET --> RR{"precise<br/>mode?"}
  RR -->|yes| CE["cross-encoder<br/>rerank top-40"] --> G1
  RR -->|no| G1
  G1{"top score<br/>≥ 0.60?"}
  G1 -->|no| REFUSE["refuse<br/><i>no API call</i>"]
  G1 -->|yes| PROMPT["build prompt:<br/>answer ONLY from<br/>these excerpts"]
  PROMPT --> LLM["Gemini"]
  LLM --> G2{"replied<br/>NOT_COVERED?"}
  G2 -->|yes| REFUSE
  G2 -->|no| CITE["assemble citations<br/>from metadata"]
  CITE --> OUT["answer + sources<br/>+ disclaimer"]
```

**The two refusal guards are the design.** `G1` is a similarity threshold that
costs nothing and catches nonsense. `G2` is the model reading the excerpts, and
it is the one that catches questions in the right subject area whose answer is
genuinely absent — the case no threshold can detect, because those questions
score *higher* than many real ones.

**Citations never pass through the model.** It writes `[1]`; the code turns `[1]`
into a citation built from that chunk's metadata. A wrong article number is
therefore structurally impossible, however the model behaves.

### Data flow of one chunk

```mermaid
flowchart LR
  T["Protection of life and<br/>personal liberty.<br/>21. No person shall be<br/>deprived of his life…"]
  M["country: India<br/>type: Article<br/>number: 21<br/>section: ''<br/>clause: ''<br/>title_source: source"]
  T -->|embedded| V["vector<br/>384 dims"]
  M -.->|NOT embedded<br/>used for filtering<br/>and citations| M2["where={country:'India'}<br/>→ 'India, Article 21'"]
```

Metadata is stored beside the vector but never embedded. That is why `type` must
be its own field rather than folded into a label: Chroma matches values exactly,
with no prefix matching, so `"Amendment I"` as a single string makes *filter to
amendments* inexpressible.

Two independent guards decide whether a question gets answered, because they
catch different failures:

1. **A similarity threshold**, before any API call. Cheap. Catches nonsense.
2. **The model reading the excerpts.** Catches questions in the right subject
   area whose answer is genuinely absent. This is the load-bearing one.

### Chunking

By article or section, not fixed-size, so each provision stays whole and every
citation points at a real legal unit.

| | records |
|---|---|
| India | 467 (Preamble + 466 articles) |
| United States | 97 (Preamble, 7 Articles, 27 Amendments, split into sections and clauses) |

Chunk metadata: `country`, `type`, `number`, `section`, `clause`, `title`,
`title_source`. All strings, empty when absent. `type` is a separate field
because **Article I and Amendment I are different law sharing a numeral**, and
Chroma's `where` filter matches values exactly, with no prefix matching.

---

## What was measured and rejected

**Hybrid search (BM25 + dense, reciprocal rank fusion).** Implemented, measured,
removed.

| mode | overall recall |
|---|---|
| dense only | **0.975** |
| BM25 only | 0.762 |
| hybrid | 0.925 |

Users ask in modern natural language; the corpus is eighteenth-century American
legal English and formal Indian legal English. Lexical overlap is poor, so BM25
contributes noise that fusion weights equally against good dense rankings.

**Cross-encoder reranking.** Kept, but off by default.

| setup | per query | recall |
|---|---|---|
| dense only | ~1s | 0.975 |
| rerank a 40-deep shortlist | ~8s | **0.988** |

A 20-deep shortlist is strictly dominated: 3.7s for the same 0.975 as not
reranking, because the provisions it recovers sit below rank 20. **A reranker
can only reorder what retrieval already returned.** Enable with `RERANK=1` or
the "Precise mode" toggle.

---

## Bugs worth reading about

Each was found by measurement, not by inspection.

**A cleanup rule deleted 3,574 characters of constitutional text.** A regex
meant to strip a trailing editorial footnote matched from an asterisk in the
middle of a provision all the way to the end. Article I §2 lost *"the sole Power
of Impeachment"*; Article I §3 lost the Senate's power to try impeachments;
Article III §2 lost trial by jury. Nothing errored — the corpus was simply
missing law, and the system refused a question it should have answered. Fixed
with a narrow pattern, a length cap, and a regression check of known phrases
that now raises if any goes missing.

**Article 2A parsed as "32A".** Superscript footnote markers are flattened into
the text by extraction, so `³2A.` became `32A`. Diagnosed initially as OCR
damage, which was wrong; the real cause is that superscripts are a different
font size, so they can be filtered precisely.

**A systematic jurisdiction bias.** Indian articles carry titles from their
source that nearly paraphrase how users ask questions; US provisions open with
eighteenth-century prose. On a probe set, all five India questions ranked 1st
and all five US questions ranked 3rd to 86th. Fixed by writing editorial titles
for US provisions (marked with `*` in the interface and tagged
`title_source: editorial` in metadata) and by retrieving per country.

**A retry loop spent 162 seconds asleep.** It looped model-then-retries, so a
rate limit on the first model triggered long sleeps while other models sat idle.
Restructured to try every model before waiting at all: 161.7s → 0.8s.

**Three evaluation failures were wrong answer keys, not defects.** Most
instructively, "what does due process of law mean" expected an Indian provision,
but Article 21 deliberately says *"procedure established by law"* rather than
*"due process"* — a distinction the drafters made on purpose. Verify the answer
key against the source before treating a miss as a bug.

---

## Running it

```bash
pip install -r requirements.txt

# Free key from https://aistudio.google.com/apikey
export GEMINI_API_KEY="..."          # PowerShell: $env:GEMINI_API_KEY="..."

python ingest/extract_india.py       # PDF  -> data/india.json
python ingest/extract_us.py          # PDF  -> data/us.json
python ingest/build_index.py         # JSON -> data/chroma

python -m streamlit run app.py       # web interface
python rag/chat.py                   # command line
python rag/evaluate.py               # evaluation, writes data/eval_results.json
python rag/evaluate.py --report      # reprint scores, no API calls
```

The vector store is not tracked; `build_index.py` regenerates it.

---

## Limitations

Stated plainly, because a system that hides these is not trustworthy.

- **The Indian text is current to roughly 2006.** It predates the 97th
  (co-operative societies), 101st (GST), 103rd (EWS reservation) and 106th
  (women's reservation) Amendments, and contains no Schedules. The interface
  discloses this. Questions about those subjects are correctly refused.
- **US provision titles are editorial**, written for this project because the
  source does not name its provisions. Marked with `*` wherever shown. The
  quoted text is unchanged.
- **The generation judge shares a model family with the generator**, which is a
  real methodological weakness in score 2.
- **The evaluation questions were written by the author**, so they may favour
  what the system does well.
- **564 chunks is small.** The HNSW index is not what makes this fast; at this
  size brute force would be indistinguishable.
- **The free API tier allows 20 requests per day per model.**
- **Single retrieval pass.** Follow-ups are handled by query rewriting, not by
  iterative retrieval.
