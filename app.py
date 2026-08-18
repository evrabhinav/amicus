"""
Phase 6: the web interface.

A thin wrapper over rag.chat.answer(). No retrieval, prompting, citation or
refusal logic lives here -- that all sits in the pipeline, which is why the CLI,
the evaluation harness and this page can each be a shell around the same
function. If logic starts migrating into this file, the eval harness can no
longer test what the user actually sees.

The `country` selection is passed through to answer(). It must be: without it
the model reports "the excerpts do not cover India" when India was never
searched, which claims a check that never happened.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "rag"))
sys.path.insert(0, str(ROOT / "ingest"))

st.set_page_config(page_title="Constitutional Reference",
                   page_icon="§", layout="centered")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,600;1,400&family=JetBrains+Mono:wght@400;500&display=swap');

:root{
  --ink:#14161a; --paper:#fbfaf8; --rule:#d8d4cd;
  --muted:#6f6a63; --faint:#9a948c; --accent:#14161a;
}
html,body,[class*="css"]{ background:var(--paper); }
.stApp{ background:var(--paper); }
.block-container{ padding-top:3rem; max-width:46rem; }

/* masthead ------------------------------------------------------------- */
.mast{ border-bottom:2px solid var(--ink); padding-bottom:.55rem; margin-bottom:.4rem; }
.mast h1{
  font-family:'EB Garamond',Georgia,serif; font-weight:600; font-size:2.35rem;
  letter-spacing:-.015em; color:var(--ink); margin:0; line-height:1.1;
}
.mast .sub{
  font-family:'JetBrains Mono',monospace; font-size:.66rem; letter-spacing:.19em;
  text-transform:uppercase; color:var(--muted); margin-top:.5rem;
}
.rule-thin{ border-top:1px solid var(--rule); margin:.35rem 0 1.6rem; }

/* answer --------------------------------------------------------------- */
.answer{
  font-family:'EB Garamond',Georgia,serif; font-size:1.14rem; line-height:1.66;
  color:var(--ink); margin:.4rem 0 1.6rem;
}
.answer p{ margin:0 0 .85rem; }
.answer strong{ font-weight:600; }
.answer ul{ margin:.3rem 0 .9rem 1.1rem; }
.answer li{ margin:.25rem 0; }

/* citations ------------------------------------------------------------ */
.cites{ border-top:1px solid var(--rule); padding-top:.9rem; }
.cites .hd{
  font-family:'JetBrains Mono',monospace; font-size:.62rem; letter-spacing:.19em;
  text-transform:uppercase; color:var(--faint); margin-bottom:.7rem;
}
.cite{ display:flex; gap:.7rem; padding:.42rem 0; border-bottom:1px dotted var(--rule); }
.cite:last-child{ border-bottom:none; }
.cite .n{
  font-family:'JetBrains Mono',monospace; font-size:.72rem; color:var(--faint);
  min-width:1.5rem; padding-top:.14rem;
}
.cite .body{ flex:1; }
.cite .ref{ font-family:'EB Garamond',serif; font-size:.98rem; color:var(--ink); }
.cite .ttl{ font-family:'EB Garamond',serif; font-style:italic;
            font-size:.9rem; color:var(--muted); }
.tag{
  font-family:'JetBrains Mono',monospace; font-size:.58rem; letter-spacing:.1em;
  border:1px solid var(--rule); padding:.06rem .34rem; color:var(--muted);
  margin-right:.4rem; vertical-align:.09rem;
}
.score{ font-family:'JetBrains Mono',monospace; font-size:.68rem; color:var(--faint); }

/* footnotes ------------------------------------------------------------ */
.note{
  font-family:'EB Garamond',serif; font-size:.86rem; font-style:italic;
  color:var(--muted); border-left:2px solid var(--rule);
  padding:.15rem 0 .15rem .8rem; margin:1.1rem 0;
}
.band{
  font-family:'JetBrains Mono',monospace; font-size:.62rem; letter-spacing:.16em;
  text-transform:uppercase; color:var(--faint);
}
.notcovered{
  font-family:'EB Garamond',serif; font-size:1.1rem; line-height:1.6;
  color:var(--ink); border:1px solid var(--rule); border-left:3px solid var(--ink);
  padding:1.1rem 1.2rem; margin:.4rem 0 1.4rem; background:#fff;
}
.disclaimer{
  font-family:'JetBrains Mono',monospace; font-size:.63rem; line-height:1.75;
  letter-spacing:.03em; color:var(--faint); border-top:1px solid var(--rule);
  padding-top:.8rem; margin-top:2.2rem;
}
/* streamlit chrome ----------------------------------------------------- */
div[data-testid="stTextInput"] input{
  font-family:'EB Garamond',serif; font-size:1.05rem; background:#fff;
  border:1px solid var(--rule); border-radius:0; padding:.7rem .85rem; color:var(--ink);
}
div[data-testid="stTextInput"] input:focus{ border-color:var(--ink); box-shadow:none; }
/* jurisdiction selector: dot and word on one baseline, evenly spaced.
   Colour is stated explicitly here as well as in .streamlit/config.toml, so the
   labels stay legible even if the theme file is missing. */
div[data-testid="stRadio"] [role="radiogroup"]{
  display:flex; gap:1.9rem; align-items:center; padding:.15rem 0 .35rem;
}
div[data-testid="stRadio"] label{
  display:inline-flex; align-items:center; gap:.5rem; margin:0; cursor:pointer;
}
div[data-testid="stRadio"] label div[data-testid="stMarkdownContainer"] p{
  font-family:'JetBrains Mono',monospace !important;
  font-size:.66rem !important; letter-spacing:.15em !important;
  text-transform:uppercase !important; color:var(--muted) !important;
  margin:0 !important; line-height:1 !important;
}
div[data-testid="stRadio"] label:hover div[data-testid="stMarkdownContainer"] p{
  color:var(--ink) !important;
}
/* Working indicator. Rendered before any model loads or API call starts, so
   there is never a silent gap between pressing enter and visible feedback.
   Streamlit's own "Running" status lives in the header, which is hidden below,
   so the app has to supply its own. */
.working{ margin:.9rem 0 1.4rem; }
.working .label{
  font-family:'JetBrains Mono',monospace; font-size:.62rem; letter-spacing:.19em;
  text-transform:uppercase; color:var(--faint); margin-bottom:.5rem;
}
.working .track{ height:2px; background:var(--rule); overflow:hidden; position:relative; }
.working .track::after{
  content:''; position:absolute; inset:0 auto 0 0; width:38%;
  background:var(--ink); animation:sweep 1.15s ease-in-out infinite;
}
@keyframes sweep{
  0%{ left:-38%; } 100%{ left:100%; }
}
#MainMenu,footer{ visibility:hidden; }
header[data-testid="stHeader"]{ background:transparent; height:0; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load():
    from chat import get_client, load_embedder
    return load_embedder(), get_client()


st.markdown(
    '<div class="mast"><h1>Constitutional Reference</h1>'
    '<div class="sub">United States &nbsp;·&nbsp; India &nbsp;·&nbsp; '
    'rights, duties &amp; the structure of government</div></div>'
    '<div class="rule-thin"></div>',
    unsafe_allow_html=True,
)

left, right = st.columns([3, 2])
with left:
    scope = st.radio("Jurisdiction", ["Both", "United States", "India"],
                     horizontal=True, label_visibility="collapsed")
with right:
    # Exposed rather than hard-coded, because it is a genuine trade and the
    # numbers are worth showing: reranking costs ~7s per query and lifts overall
    # retrieval recall from 0.975 to 0.988.
    precise = st.toggle("Precise mode", value=False,
                        help="Rerank with a cross-encoder. Retrieval recall "
                             "0.975 → 0.988, at about 7 seconds per query.")
country = {"Both": None, "United States": "US", "India": "India"}[scope]

question = st.text_input(
    "Question", placeholder="Ask about a constitutional provision…",
    label_visibility="collapsed",
)

if question:
    # Drawn first, before the embedding model loads and before any API call, so
    # the user never faces a silent pause wondering whether anything happened.
    status = st.empty()

    def working(label):
        status.markdown(
            f'<div class="working"><div class="label">{label}</div>'
            f'<div class="track"></div></div>', unsafe_allow_html=True)

    working("Loading models" if "loaded" not in st.session_state else "Searching")
    try:
        embedder, client = load()
        st.session_state["loaded"] = True
    except SystemExit as exc:
        status.empty()
        st.markdown(f'<div class="notcovered">{exc}</div>', unsafe_allow_html=True)
        st.stop()

    from chat import answer
    from pipeline import NOT_COVERED, _band
    from build_index import cite

    # Conversation history, kept so a follow-up ("can it be restricted?") can be
    # rewritten into a standalone question before retrieval. It is NOT pasted
    # into the answer prompt: answers still come only from the retrieved
    # excerpts, so citations always match what the model actually read.
    st.session_state.setdefault("history", [])
    seen = st.session_state.setdefault("asked", set())

    rewritten_as = {}

    def note(msg):
        # generate() reports failover and backoff through this. Surfacing it
        # means a slow turn shows WHY it is slow instead of looking frozen.
        if msg.startswith("[interpreted as: "):
            rewritten_as["q"] = msg[len("[interpreted as: "):-1]
            working("Resolving follow-up")
        elif "waiting" in msg or "busy" in msg:
            working(msg.strip("[]"))

    working("Searching the constitutional text"
            if not precise else "Searching · precise mode")
    try:
        text, hits, best = answer(question, country=country, embedder=embedder,
                                  client=client, rerank=precise,
                                  history=st.session_state["history"],
                                  notify=note)
    except Exception as exc:
        status.empty()
        st.markdown(
            f'<div class="notcovered">The language model is unavailable right '
            f'now.<br><br><span style="font-size:.85rem">{type(exc).__name__}: '
            f'{str(exc)[:180]}</span></div>', unsafe_allow_html=True)
        st.stop()
    status.empty()

    if question not in seen:
        seen.add(question)
        st.session_state["history"].append(
            (question, text.split("Sources (")[0].strip()[:300]))
        st.session_state["history"] = st.session_state["history"][-6:]

    if rewritten_as:
        st.markdown(
            f'<div class="note">Read as a follow-up and searched as: '
            f'&ldquo;{rewritten_as["q"]}&rdquo;</div>', unsafe_allow_html=True)

    if text.strip() == NOT_COVERED.strip():
        st.markdown(
            '<div class="notcovered">Not covered by these documents.<br><br>'
            'This assistant answers only from the constitutions of the United '
            'States and India. It will not guess at an answer the text does '
            'not contain.</div>', unsafe_allow_html=True)
    else:
        body = text.split("Sources (")[0].strip()
        html = "".join(f"<p>{ln}</p>" for ln in body.split("\n") if ln.strip())
        st.markdown(f'<div class="answer">{html}</div>', unsafe_allow_html=True)

        rows = []
        editorial = False
        for i, h in enumerate(hits, 1):
            m = h["meta"]
            editorial |= m.get("title_source") == "editorial"
            star = "*" if m.get("title_source") == "editorial" else ""
            rows.append(
                f'<div class="cite"><div class="n">[{i}]</div><div class="body">'
                f'<span class="tag">{m["country"]}</span>'
                f'<span class="ref">{cite(m, mark_editorial=False).split(", ", 1)[1].split(" (")[0]}</span>'
                f'<div class="ttl">{m.get("title", "")}{star}</div></div>'
                f'<div class="score">{h["score"]:.2f}</div></div>'
            )
        st.markdown(
            f'<div class="cites"><div class="hd">Sources &nbsp;·&nbsp; '
            f'{_band(best)}</div>{"".join(rows)}</div>',
            unsafe_allow_html=True)

        if editorial:
            st.markdown(
                '<div class="note">* Provision title written for this tool. The '
                'source document does not name its provisions; the quoted text '
                'is unchanged.</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="disclaimer">'
    'LEGAL INFORMATION, NOT LEGAL ADVICE — for advice about your situation, '
    'consult a qualified lawyer.<br>'
    'US text: National Constitution Center. India text: India Code, current to '
    'approximately 2006 and not including later amendments.'
    '</div>', unsafe_allow_html=True)
