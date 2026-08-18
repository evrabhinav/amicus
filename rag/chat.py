"""
Phase 4: the chat loop.

`answer()` is a plain function, callable without a terminal. The CLI below is a
thin wrapper over it, and the Streamlit UI in Phase 6 will be another one. The
evaluation harness in Phase 5 needs to run dozens of questions programmatically,
which is only possible if the logic lives here rather than inside an interface.

Nothing in this file decides what is true. Retrieval picks the excerpts, the
prompt constrains the model to them, and citations are rebuilt from metadata.
"""

import os
import re
import sys
import time
from pathlib import Path

# Quiet the model-loading chatter (HF token notice, weight-loading progress bar,
# BertModel load report). Set before importing anything that pulls in
# transformers, or the library reads its defaults first and prints anyway.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import logging   # noqa: E402
import warnings  # noqa: E402

for name in ("huggingface_hub", "transformers", "sentence_transformers"):
    logging.getLogger(name).setLevel(logging.ERROR)
warnings.filterwarnings("ignore", module="huggingface_hub")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import (DISCLAIMER, MIN_SIMILARITY, NOT_COVERED,               # noqa: E402
                      RESULTS_PER_QUERY, build_prompt, render, retrieve,
                      rewrite_query)
from build_index import MODEL_NAME                                            # noqa: E402
from sentence_transformers import SentenceTransformer                         # noqa: E402

# Overridable, because free-tier availability changes and models get retired.
# Note that models.list() is not a reliable guide: gemini-2.5-flash is still
# listed but generate_content rejects it with 404 "no longer available to new
# users". Confirm a model by calling it, not by finding it in the listing.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")

# The free tier returns 503 under load, intermittently and without warning. That
# is a normal operating condition here, not an exception, so the caller retries
# with backoff and then falls back to another model rather than failing the
# user's question. Order matters: preferred model first.
FALLBACK_MODELS = ["gemini-3-flash-preview", "gemini-flash-lite-latest"]
RETRIES = 4
TIMEOUT_MS = 30_000
MAX_OUTPUT_TOKENS = 700
RATE_LIMIT_WAIT = 20      # fallback when the API does not state a retryDelay
MAX_BACKOFF = 60          # never make a user wait longer than this for one turn

# Models retired for this account (404). Not used for rate limiting, which is
# temporary; see generate().
_exhausted = set()


def load_embedder():
    """Load the embedding model.

    The loader prints one HF Hub notice about unauthenticated requests. It is
    written below Python's sys.stderr, so neither the logging settings above nor
    contextlib.redirect_stderr suppress it. It is harmless and does not affect
    results; setting HF_TOKEN would remove it. Left visible rather than papered
    over with code that does not actually work.
    """
    return SentenceTransformer(MODEL_NAME)


def get_client():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit(
            "GEMINI_API_KEY is not set.\n"
            "  Get a free key at https://aistudio.google.com/apikey\n"
            '  PowerShell:  $env:GEMINI_API_KEY = "your-key-here"'
        )
    from google import genai
    return genai.Client(api_key=key)


def _retry_delay(exc):
    """Seconds the API asked us to wait, if it said. None otherwise.

    A 429 carries a RetryInfo with e.g. retryDelay: '53s'. The free tier's real
    constraint is GenerateRequestsPerDayPerProjectPerModel-FreeTier -- 20
    requests per day PER MODEL, so three models give 60 calls a day. Once those
    are gone no backoff helps, which is why the caller stops after RETRIES
    rounds rather than waiting indefinitely.
    """
    m = re.search(r"'retryDelay':\s*'(\d+(?:\.\d+)?)s'", str(exc))
    return float(m.group(1)) if m else None


def generate(client, prompt, notify=None):
    """Call Gemini, surviving transient 503s, exhausted quota, and retired models.

    503 means the tier is momentarily busy: wait briefly and retry the model.
    429 (quota) and 404 (retired) will not improve by retrying: move on at once.

    Every wait is announced. A silent retry loop is indistinguishable from a
    hang, and this one is on the path between a user pressing enter and seeing
    anything at all.
    """
    from google.genai import errors, types

    say = notify or (lambda msg: None)
    # Without a timeout a stalled connection blocks the loop indefinitely.
    # Generation time scales with tokens PRODUCED, not with prompt size, so the
    # output cap is the lever that matters for latency. 700 is comfortably above
    # the longest correct answer in the evaluation set (a two-jurisdiction reply
    # runs ~350 tokens), so it bounds runaway responses without truncating real
    # ones. thinking_budget=0 disables extended reasoning, which this task does
    # not need and which otherwise dominates the wait.
    config = types.GenerateContentConfig(
        http_options=types.HttpOptions(timeout=TIMEOUT_MS),
        max_output_tokens=MAX_OUTPUT_TOKENS,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )

    last = None
    models = [GEMINI_MODEL] + [m for m in FALLBACK_MODELS if m != GEMINI_MODEL]

    # Breadth first, then wait. Rate limits are per model, so when one is busy
    # another is usually free -- trying them all costs a fraction of a second,
    # whereas sleeping on the first one costs RATE_LIMIT_WAIT. An earlier
    # version looped model-then-retries and spent 162 seconds on a single
    # answer, almost all of it asleep beside models that would have replied.
    for round_no in range(RETRIES):
        if round_no:
            # Honour the server's own retryDelay when it gives one. Guessing a
            # backoff either wastes time or hammers the API; the API knows.
            wait = min(_retry_delay(last) or RATE_LIMIT_WAIT * round_no,
                       MAX_BACKOFF)
            say(f"[all models busy, waiting {wait:.0f}s]")
            time.sleep(wait)
        for model in models:
            if model in _exhausted:                  # 404: retired for this account
                continue
            try:
                reply = client.models.generate_content(
                    model=model, contents=prompt, config=config
                )
                return (reply.text or "").strip()
            except errors.ServerError as exc:        # 503, momentarily busy
                last = exc
            except errors.ClientError as exc:
                last = exc
                if "429" not in str(exc):
                    _exhausted.add(model)
                    say(f"[{model} unavailable]")
    raise RuntimeError(f"all Gemini models failed; last error: {last}")


def answer(question, country=None, embedder=None, client=None,
           n=RESULTS_PER_QUERY, notify=None, rerank=None, history=None):
    """Answer one question. Returns (text, hits, best_score).

    Two guards, in order of cost:
      1. below MIN_SIMILARITY -> refuse without spending an API call
      2. the model replies NOT_COVERED after reading the excerpts
    """
    embedder = embedder or SentenceTransformer(MODEL_NAME)
    client = client or get_client()

    # Costs nothing on the first turn: rewrite_query returns immediately when
    # there is no history, so single-turn behaviour is byte-for-byte unchanged.
    query, rewritten = rewrite_query(
        question, history, lambda p: generate(client, p, notify=notify))
    if rewritten:
        notify and notify(f"[interpreted as: {query}]")

    hits, best = retrieve(query, n=n, country=country, model=embedder,
                          rerank=rerank)

    if not hits:                                   # guard 1
        return NOT_COVERED, [], best
    # The rewritten query is what was retrieved on, so it is what the model must
    # answer. Answering the raw follow-up against these excerpts would mismatch.
    reply = generate(client, build_prompt(query, hits, country=country),
                     notify=notify)
    return render(reply, hits, best), hits, best


HELP = """Commands:
  /india      restrict answers to the Constitution of India
  /us         restrict answers to the Constitution of the United States
  /all        search both (default)
  /help       show this
  /quit       exit"""


def main():
    # Checked before the embedding model loads, so a missing key fails in a
    # second instead of after a slow startup.
    client = get_client()

    print("Constitutional information assistant  (US and India)")
    print(DISCLAIMER)
    print(f"\nRetrieval threshold {MIN_SIMILARITY}. Type /help for commands.")
    print("loading embedding model...", end="", flush=True)
    embedder = load_embedder()
    print(" ready\n")
    history = []
    country = None

    while True:
        try:
            scope = f" [{country}]" if country else ""
            # Piped input can carry a byte-order mark on the first line, which
            # would stop "/us" from matching a command. Strip it.
            question = input(f"you{scope}> ").lstrip("﻿").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not question:
            continue
        if question in ("/quit", "/exit"):
            return
        if question == "/help":
            print(HELP + "\n")
            continue
        if question in ("/india", "/us", "/all"):
            country = {"/india": "India", "/us": "US", "/all": None}[question]
            print(f"scope: {country or 'both countries'}\n")
            continue

        print("thinking...", end="", flush=True)
        try:
            text, _, best = answer(question, country=country, embedder=embedder,
                                   client=client, history=history,
                                   notify=lambda m: print(f"\n{m}", flush=True))
        except Exception as exc:                    # keep the session alive
            print(f"\r[error] {type(exc).__name__}: {exc}\n")
            continue
        print(f"\r{' ' * 12}\r{text}\n")
        history.append((question, text.split("Sources (")[0].strip()[:300]))
        history = history[-6:]


if __name__ == "__main__":
    main()
