"""
Phase 3: retrieve, judge the match, and build the prompt.

Two independent guards decide whether a question gets answered, because they
catch different failures:

  1. SIMILARITY THRESHOLD (here). Cheap, runs before any API call. Catches
     questions that are nowhere near the corpus.
  2. THE MODEL READING THE TEXT (the prompt below). Catches questions that look
     topically close but are not actually answered by the retrieved provisions.

Guard 2 is the important one. Measured on this corpus, questions in the right
subject area but absent from the documents score 0.694-0.753 -- higher than five
of eight genuinely answerable questions. "What does the Constitution say about
GST?" scores 0.698 and returns Article 393, which reads "This Constitution may
be called the Constitution of India." No threshold separates that from a real
hit, but a model told to answer only from the excerpt can see it plainly.

Citations are assembled from metadata, never written by the model. The model
refers to sources by number; cite() turns the number back into a citation.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ingest"))

from build_index import MODEL_NAME, cite, get_collection      # noqa: E402
from sentence_transformers import SentenceTransformer          # noqa: E402

# Set below the lowest observed in-scope score (0.676) rather than in the middle
# of the gap to the highest nonsense score (0.664). A false reject is a failure
# the user sees; a false accept costs one API call and is caught by guard 2.
# Tuning to the 0.012 gap would be overfitting to a 14-question probe set.
MIN_SIMILARITY = 0.60

# Excerpts per answer, split evenly between the two countries when unfiltered.
# Swept against the 60-question set: cross-jurisdiction recall runs 0.78 at n=4,
# 0.88 at n=6, 0.91 at n=8, and 0.91 at n=10, so 8 is where it stops paying.
RESULTS_PER_QUERY = 8

# Two-stage retrieval. The bi-encoder embeds question and document separately,
# which is what makes the index searchable but also what limits it: it never
# compares the two directly. A cross-encoder reads the pair together and scores
# it, which is far more accurate and far too slow to run over 564 documents.
# So: retrieve wide and cheap, then rescore the shortlist.
#
# Measured on the 60-question set (overall retrieval recall):
#   dense only, 4 per country          0.975
#   rerank a 20-per-country shortlist  0.975
#   rerank a 40-per-country shortlist  0.988   <- cross-jurisdiction 0.93 -> 0.97
# Depth 20 gains nothing because the provisions it misses sit below rank 20;
# recall over the raw candidate list only reaches 1.000 at depth 40, and a
# reranker can never recover a document retrieval did not return.
# Off by default. Measured on this machine: reranking a 40-deep shortlist costs
# ~7.0s per query against ~0.05s for dense retrieval alone, to buy overall recall
# of 0.988 against 0.975. Seven seconds of an interactive wait for 1.3 points is
# a poor trade, so it is opt-in rather than always on.
# A 20-deep shortlist is strictly dominated: 3.7s for the same 0.975 as not
# reranking at all, because the provisions it recovers sit below rank 20.
RERANK = os.environ.get("RERANK", "0") != "0"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_DEPTH = 40           # candidates per country before rescoring

_cross_encoder = None


def get_reranker():
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder
        _cross_encoder = CrossEncoder(RERANK_MODEL, max_length=512)
    return _cross_encoder

# These describe how closely the retrieved text matches the QUESTION'S WORDING.
# They are not confidence in the answer, and are deliberately not shown as a
# percentage: 0.753 rendered as "75% confident" would be a false claim on an
# answer that is wrong.
BANDS = [(0.78, "strong match"), (0.68, "moderate match"), (0.0, "weak match")]

DISCLAIMER = ("This is legal information drawn from constitutional text, not legal "
              "advice. For advice about your situation, consult a qualified lawyer.")

NOT_COVERED = (
    "I can only answer questions about the constitutions of the United States and "
    "India, covering rights, duties, and the structure of government.\n\n"
    "That question does not appear to be covered by those documents, so I am not "
    "going to guess at an answer."
)

SYSTEM = """You are a legal information assistant. You answer questions using ONLY the \
constitutional excerpts provided to you below. You cover two documents: the Constitution \
of the United States and the Constitution of India.

Rules you must follow:

1. Use ONLY the excerpts provided. Do not use anything else you know about \
constitutional law. If the excerpts do not contain the answer, say so.
2. If the excerpts do not answer the question, reply exactly: NOT_COVERED
   Do this even when the excerpts are on a related topic. Being close to the subject \
is not the same as containing the answer.
3. Refer to sources by their number in square brackets, like [1] or [2]. Do not write \
out article numbers or amendment numbers yourself; the citation is added afterwards \
from the source record.
4. Always make clear which country a provision comes from, using the country shown on \
the excerpt.
5. If the question touches both countries, answer for each one separately and do not \
blend them into a single statement.
6. Only discuss a country you were actually given an excerpt from. Never say that a \
country's constitution does not cover something: you have been shown a handful of \
excerpts, not the whole document, so a provision missing from them is not a provision \
missing from that constitution. Simply do not mention that country.
7. Answering for only one country is CORRECT and expected when only that country's \
excerpts were provided. That is a complete answer, not a partial one. Do not reply \
NOT_COVERED merely because you cannot cover both countries.
8. State what the text says. Do not advise the reader on what to do."""


# Follow-up questions are a RETRIEVAL problem, not a prompting one. "Can it be
# restricted?" is meaningless to an embedding model, which cannot resolve "it".
# Pasting history into the answer prompt does not help: retrieval still runs on
# the bare follow-up and returns the wrong provisions, and the citations shown
# then do not match what the model actually used.
#
# So the follow-up is rewritten into a standalone question BEFORE retrieval, and
# everything downstream -- threshold, citations, refusal guards -- is unchanged.
REWRITE_PROMPT = """Rewrite the follow-up question as a standalone question that \
makes sense with no conversation history.

Rules:
- Replace pronouns and references ("it", "that", "there") with what they refer to.
- Add ONLY detail that appears in the conversation. Invent nothing.
- If the follow-up already stands alone, return it unchanged.
- Return the rewritten question and nothing else.

CONVERSATION:
{history}

FOLLOW-UP: {question}

STANDALONE QUESTION:"""

HISTORY_TURNS = 3        # older turns rarely bind a pronoun and only add noise


def rewrite_query(question, history, generate_fn):
    """Resolve a follow-up against recent history. Returns (query, rewritten?).

    Any failure returns the original question. A rewrite that cannot be produced
    must never cost the user their answer.
    """
    if not history:
        return question, False
    recent = history[-HISTORY_TURNS:]
    convo = "\n".join(f"Q: {q}\nA: {a}" for q, a in recent)
    try:
        out = generate_fn(REWRITE_PROMPT.format(history=convo, question=question))
    except Exception:
        return question, False
    out = out.strip().strip('"').split("\n")[0].strip()
    # Guard against a model that returns commentary or an empty string instead
    # of a question. Length is a crude but effective check.
    if not out or len(out) > 300:
        return question, False
    return out, out.lower() != question.strip().lower()


def _band(score):
    return next(label for floor, label in BANDS if score >= floor)


def _query(vector, n, country):
    res = get_collection().query(
        query_embeddings=[vector.tolist()],
        n_results=n,
        where={"country": country} if country else None,
    )
    return [
        {"score": 1 - dist, "meta": meta, "text": doc}
        for meta, dist, doc in zip(res["metadatas"][0], res["distances"][0],
                                   res["documents"][0])
    ]


def retrieve(question, n=RESULTS_PER_QUERY, country=None, model=None, rerank=None):
    """Return (hits, best_score). hits is [] when nothing clears the threshold.

    With no jurisdiction filter this searches each country separately and merges,
    rather than taking a single global top-n. A global top-n lets whichever
    country phrases a concept closer to the question take every slot: India has
    467 records to the US's 97, and on "what protects freedom of speech?" the
    unmerged search returned three Indian articles and pushed the First
    Amendment out. Searching per country guarantees both jurisdictions get
    considered, which is the whole point of a two-country assistant.
    """
    model = model or SentenceTransformer(MODEL_NAME)
    vector = model.encode(question, normalize_embeddings=True)

    use_rerank = RERANK if rerank is None else rerank
    depth = RERANK_DEPTH if use_rerank else None
    groups = [country] if country else ["India", "US"]
    slots = n if country else max(1, n // 2)

    hits = []
    for c in groups:
        cand = _query(vector, depth or slots, c)
        if use_rerank and cand:
            scores = get_reranker().predict([(question, h["text"]) for h in cand])
            cand = [h for _, h in sorted(zip(scores, cand),
                                         key=lambda t: -t[0])]
        hits.extend(cand[:slots])

    # Ordered by embedding similarity regardless, because the threshold and the
    # reported band are calibrated on those scores, not on cross-encoder logits.
    hits.sort(key=lambda h: -h["score"])
    best = hits[0]["score"] if hits else 0.0
    return ([] if best < MIN_SIMILARITY else hits), best


def build_prompt(question, hits, country=None):
    """Assemble the message sent to the LLM, with numbered, citable excerpts.

    When the search was restricted to one country the model is told so. Without
    that it reports "the excerpts for the United States do not contain..." when
    no US provision was ever searched, which claims a check that never happened.
    """
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(f"[{i}] Country: {h['meta']['country']}\n"
                      f"Source: {cite(h['meta'])}\n"
                      f"{h['text']}")
    excerpts = "\n\n".join(blocks)

    scope = ""
    if country:
        scope = (f"\n\nSCOPE: This search was restricted to {country} at the user's "
                 f"request. Only {country} provisions were searched. Answer for "
                 f"{country} alone and do not comment on any other country, since "
                 f"you have not been shown its provisions.")
    return f"{SYSTEM}{scope}\n\nEXCERPTS:\n\n{excerpts}\n\nQUESTION: {question}"


def render(answer, hits, best):
    """Turn the model's reply into the final response shown to the user.

    The model writes [1]; this maps that back to a citation built from metadata,
    so a wrong article number cannot originate from the model.
    """
    if not hits or answer.strip() == "NOT_COVERED":
        return NOT_COVERED

    lines = [answer.strip(), "", f"Sources ({_band(best)}):"]
    for i, h in enumerate(hits, 1):
        lines.append(f"  [{i}] {cite(h['meta'])}  ({h['score']:.2f})")
    if any(h["meta"].get("title_source") == "editorial" for h in hits):
        lines.append("")
        lines.append("  * Provision title written for this tool; the source document "
                     "does not name its provisions. The quoted text is unchanged.")
    lines += ["", DISCLAIMER]
    return "\n".join(lines)


if __name__ == "__main__":
    model = SentenceTransformer(MODEL_NAME)
    for q in ["What protects freedom of speech?",
              "How do I cook pasta carbonara?",
              "What does the Constitution say about GST?"]:
        hits, best = retrieve(q, model=model)
        print("=" * 78)
        print(f"Q: {q}\n   best score {best:.3f} -> "
              f"{'REJECTED before any API call' if not hits else _band(best)}")
        if hits:
            for i, h in enumerate(hits, 1):
                print(f"   [{i}] {h['score']:.3f}  {cite(h['meta'])[:88]}")
