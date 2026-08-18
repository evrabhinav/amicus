"""
Phase 5: evaluation. Three scores, because the system fails in three ways.

  1. RETRIEVAL   Did the right provision come back in the top k?
                 Scored as recall: of the provisions that should have been
                 retrieved, how many were? Cross-jurisdiction questions expect
                 one per country, so answering only the India half scores 0.5,
                 not 1.0. Needs no LLM.

  2. GENERATION  Is the answer supported by the retrieved text, does it actually
                 answer the question, and are its claims cited? Scored by an LLM
                 judge that sees ONLY the excerpts and the answer, never the
                 model's reasoning. Plus a mechanical check that [n] markers are
                 present, which is a cross-check on the judge rather than a
                 substitute for it.

  3. REFUSAL     For questions with no answer in the corpus, did it say so?
                 Refusing before the API call (guard 1, similarity) is cheaper
                 than refusing after (guard 2, the model reading the text), but
                 both count as correct. Guard 2 is the one that catches
                 questions in the right subject area, which similarity cannot.

Run in two passes so free-tier quota exhaustion never loses work:
    python rag/evaluate.py            generate answers, score retrieval + refusal
    python rag/evaluate.py --judge    add generation scores to the saved results
Both accept --resume to continue a run that ran out of quota.
"""

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chat import answer, generate, get_client, load_embedder      # noqa: E402
from evalset import QUESTIONS                                      # noqa: E402
from pipeline import MIN_SIMILARITY, NOT_COVERED                   # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "data" / "eval_results.json"
PAUSE = 5.0        # free-tier limits are per minute; pace the suite to stay under

JUDGE_PROMPT = """You are grading a retrieval-augmented answer. You see the \
question, the excerpts the system was given, and the answer it produced.

Grade ONLY against the excerpts. Do not use your own knowledge of constitutional \
law. An answer stating something true that is NOT in the excerpts is unsupported, \
because the system had no basis for it.

Return strict JSON with exactly these keys and no other text:
{{"supported": true|false, "answers_question": true|false, "cited": true|false, "why": "one short sentence"}}

  supported        every factual claim in the answer appears in the excerpts
  answers_question the answer addresses what was asked
  cited            claims carry bracket markers such as [1] or [2]

EXCERPTS:
{excerpts}

QUESTION: {question}

ANSWER:
{answer}"""


def rid(meta):
    return "-".join(p for p in (meta["country"], meta["type"], meta["number"],
                                meta["section"], meta.get("clause", "")) if p)


def score_retrieval(expect, sources):
    """Recall over the provisions that should have been retrieved.

    An entry may be a list of alternatives, satisfied by any one of them. Some
    questions have more than one defensible answer -- "who is the executive head
    of a State" is answered by Article 153 (there shall be a Governor) or 154
    (executive power is vested in the Governor) -- and marking one of those
    wrong would measure my labelling, not the system.
    """
    if not expect:
        return None
    hit = 0
    for slot in expect:
        options = slot if isinstance(slot, (list, tuple)) else [slot]
        hit += any(o in sources for o in options)
    return hit / len(expect)


def run_answers(resume):
    done = {}
    if resume and RESULTS.exists():
        done = {r["question"]: r for r in json.loads(RESULTS.read_text(encoding="utf-8"))
                if not r.get("error")}
        print(f"resuming: {len(done)} answers already recorded\n")

    embedder, client = load_embedder(), get_client()
    rows = []
    for i, (category, question, expect) in enumerate(QUESTIONS, 1):
        if question in done:
            rows.append(done[question])
            continue
        try:
            text, hits, best = answer(question, embedder=embedder, client=client)
        except Exception as exc:
            rows.append({"category": category, "question": question, "expect": expect,
                         "error": f"{type(exc).__name__}", "best": 0.0,
                         "sources": [], "text": ""})
            print(f"{i:>3}. [ERR ] {category:<8} {question[:50]}")
            continue

        sources = [rid(h["meta"]) for h in hits]
        refused = text.strip() == NOT_COVERED.strip()
        row = {
            "category": category, "question": question, "expect": expect,
            "best": round(best, 3), "sources": sources, "text": text,
            # Kept so the judge can check the answer against what the model was
            # actually shown, rather than against its own knowledge.
            "excerpts": [h["text"] for h in hits],
            "refused": refused,
            "refused_before_api": refused and best < MIN_SIMILARITY,
            "retrieval": score_retrieval(expect, sources),
            "has_citation": bool(re.search(r"\[\d+\]", text)),
            "error": None,
        }
        rows.append(row)
        r = row["retrieval"]
        print(f"{i:>3}. {category:<8} {best:.3f}  "
              f"recall={'n/a' if r is None else f'{r:.2f}'}  "
              f"{'REFUSED' if refused else 'answered':<9} {question[:44]}")
        time.sleep(PAUSE)

    RESULTS.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def run_judge(resume):
    rows = json.loads(RESULTS.read_text(encoding="utf-8"))
    client = get_client()
    for i, r in enumerate(rows, 1):
        if r.get("error") or r["refused"]:
            continue                       # nothing generated to grade
        if resume and r.get("judge"):
            continue
        excerpts = "\n\n".join(
            f"[{n}] {sid}\n{doc}"
            for n, (sid, doc) in enumerate(zip(r["sources"], r.get("excerpts", [])), 1)
        )
        prompt = JUDGE_PROMPT.format(excerpts=excerpts, question=r["question"],
                                     answer=r["text"])
        try:
            raw = generate(client, prompt)
            match = re.search(r"\{.*\}", raw, re.S)
            r["judge"] = json.loads(match.group(0)) if match else {"error": raw[:120]}
        except Exception as exc:
            r["judge"] = {"error": f"{type(exc).__name__}"}
        v = r["judge"]
        print(f"{i:>3}. supported={v.get('supported')} "
              f"answers={v.get('answers_question')} cited={v.get('cited')}  "
              f"{r['question'][:44]}")
        time.sleep(PAUSE)
    RESULTS.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def report(rows):
    print("\n" + "=" * 76)
    print("1. RETRIEVAL  (recall of the provisions that should have been retrieved)")
    by = defaultdict(list)
    for r in rows:
        if r.get("retrieval") is not None:
            by[r["category"]].append(r["retrieval"])
    for cat in ("us", "india", "both"):
        vals = by[cat]
        if vals:
            perfect = sum(1 for v in vals if v == 1.0)
            print(f"   {cat:<8} recall {sum(vals)/len(vals):.2f}   "
                  f"fully correct {perfect}/{len(vals)}")
    allv = [v for vals in by.values() for v in vals]
    print(f"   {'OVERALL':<8} recall {sum(allv)/len(allv):.2f}")

    print("\n2. GENERATION  (judged against the excerpts the model was given)")
    judged = [r for r in rows if isinstance(r.get("judge"), dict)
              and "error" not in r["judge"]]
    if not judged:
        print("   not run yet  (python rag/evaluate.py --judge)")
    else:
        for key, label in [("supported", "supported by excerpts"),
                           ("answers_question", "answers the question"),
                           ("cited", "claims cited")]:
            ok = sum(1 for r in judged if r["judge"].get(key))
            print(f"   {label:<24} {ok}/{len(judged)}")
        mech = sum(1 for r in judged if r["has_citation"])
        print(f"   {'[n] markers present':<24} {mech}/{len(judged)}  (mechanical check)")

    print("\n3. REFUSAL  (questions with no answer in the corpus)")
    for cat in ("nonsense", "absent"):
        group = [r for r in rows if r["category"] == cat and not r.get("error")]
        ok = sum(1 for r in group if r["refused"])
        early = sum(1 for r in group if r.get("refused_before_api"))
        print(f"   {cat:<10} {ok}/{len(group)} refused   "
              f"({early} before any API call, {ok - early} by the model)")
    wrong = [r for r in rows if r["category"] in ("us", "india", "both")
             and r.get("refused")]
    print(f"   over-refusal: {len(wrong)} answerable question(s) wrongly refused")

    errs = [r for r in rows if r.get("error")]
    if errs:
        print(f"\n{len(errs)} question(s) could not be run: "
              f"{', '.join(sorted({r['error'] for r in errs}))}")
        print("re-run with --resume to complete them.")

    print("\nFAILURES")
    for r in rows:
        if r.get("error"):
            continue
        bad = []
        if r["retrieval"] is not None and r["retrieval"] < 1.0:
            missing = [e for e in r["expect"] if e not in r["sources"]]
            bad.append(f"missed {missing}")
        if r["category"] in ("nonsense", "absent") and not r["refused"]:
            bad.append("answered when it should have refused")
        if r["category"] not in ("nonsense", "absent") and r["refused"]:
            bad.append("refused when it should have answered")
        j = r.get("judge")
        if isinstance(j, dict) and "error" not in j:
            if not j.get("supported"):
                bad.append(f"unsupported: {j.get('why', '')}")
            elif not j.get("answers_question"):
                bad.append(f"off-target: {j.get('why', '')}")
        if bad:
            print(f"  [{r['category']}] {r['question']}")
            for b in bad:
                print(f"      {b}")


if __name__ == "__main__":
    resume = "--resume" in sys.argv
    if "--judge" in sys.argv:
        rows = run_judge(resume)
    elif "--report" in sys.argv:
        rows = json.loads(RESULTS.read_text(encoding="utf-8"))
    else:
        rows = run_answers(resume)
    report(rows)
    print(f"\nresults: {RESULTS}")
