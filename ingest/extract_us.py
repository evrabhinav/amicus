"""
US ingestion: turn the Constitution of the United States PDF into records.

This document is set in TWO COLUMNS. pdfplumber's reader interleaves them
("Amendment VI. Amendment XII." on one line), so this parser uses pypdf, whose
reading order follows the columns correctly -- verified by checking that every
heading comes out in document order, Article I through VII then Amendment I
through XXVII with their sections nested in the right places.

Unlike the India document there are no marginal notes, so no coordinate work is
needed. The headings are textually unambiguous, which is why this parser works
on the text stream rather than on word positions.

Two numbering systems share the document and must not be confused: Article I
creates Congress, Amendment I protects speech. They are different law with the
same numeral, which is why `type` is a separate metadata field.
"""

import re

from pypdf import PdfReader

from us_titles import CLAUSE_PREFIX, CLAUSE_SPLIT, CLAUSE_TITLES, TITLES

PDF_PATH = r"c:\Users\Abhinav\OneDrive\Desktop\AI 0-1\us_constitution.pdf"

# The running header is letter-spaced, so it extracts as single characters.
RUNNING_HEADER = re.compile(
    r"C\s+O\s+N\s+S\s+T\s+I\s+T\s+U\s+T\s+I\s+O\s+N\s+O\s+F\s+"
    r"T\s+H\s+E\s+U\s+N\s+I\s+T\s+E\s+D\s+S\s+T\s+A\s+T\s+E\s+S"
)
PUBLISHER = re.compile(r"NATIONAL CONSTITUTION CENTER")

# Editorial asides added by the publisher. These are stripped because 9 of the
# 10 cross-reference a DIFFERENT provision -- Amendment XIV's note names
# "Article I, Section 2" -- so retrieval would surface the wrong chunk while
# the citation printed from metadata named another. The "Passed by Congress...
# Ratified..." sentences are kept: they carry no cross-references and are useful.
EDITORIAL_NOTE = re.compile(r"\(Note:.*?\)", re.S)

# The signature block is a list of names, not a legal provision.
SIGNATURES = re.compile(r"Done in Convention by the Unanimous Consent.*?(?=Amendment\s+I\.)", re.S)

# Two ratification years lose their leading digit where the line wraps. Verified
# at glyph level: the '1' is not in the PDF at all, so this is a defect in the
# published file rather than an extraction fault. Corrected here, in code, so
# the repair is reproducible and reviewable instead of a hand-edit of the source.
# Both sit in publisher editorial lines; no constitutional text is affected.
SOURCE_DEFECTS = [
    ("Ratified December 5, 933.", "Ratified December 5, 1933."),     # 21st Amendment
    ("Ratified February 27, 951.", "Ratified February 27, 1951."),   # 22nd Amendment
]

# A trailing editorial footnote naming the amendment that altered the provision.
# Anchored to the specific verbs the publisher uses, and capped in length, so it
# cannot run away into the provision itself. See normalise() for why that matters.
EDITORIAL_FOOTNOTE = re.compile(
    r"\s*\*+\s*(?:Changed|Superseded|Repealed|Modified|Amended)\s+by\b[^.]*\.\s*$"
)
MAX_FOOTNOTE = 120

HEADING = re.compile(
    r"(?P<article>Article\.?\s+(?P<article_n>[IVX]+)\.)"
    r"|(?P<amendment>Amendment\s+(?P<amendment_n>[IVXL]+)\.)"
    r"|(?P<section>\bSECTION\.?\s+(?P<section_n>\d+)\.?)"
)


def load_text(pdf_path=PDF_PATH):
    """Extract the document as one cleaned string, in reading order."""
    text = "\n".join(p.extract_text() or "" for p in PdfReader(pdf_path).pages)

    # A spacing flaw in the source renders Article IV as "Article. I V.".
    # Matched by pattern, not by literal: pypdf separates heading words with
    # two spaces, so a literal replacement silently does nothing -- and the
    # cost of that silence is Article IV vanishing and its four sections being
    # filed under Article III.
    text = re.sub(r"Article\.\s+I\s+V\.", "Article. IV.", text)

    text = RUNNING_HEADER.sub(" ", text)
    text = PUBLISHER.sub(" ", text)
    text = EDITORIAL_NOTE.sub(" ", text)
    text = SIGNATURES.sub(" ", text)

    # 87 words are split across line breaks ("wit- nesses" -> "witnesses").
    # Hyphens inside a word ("Vice-President") have no following space, so
    # they are left alone.
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)

    # Fail loudly if the upstream file is ever corrected, so this parser does
    # not go on silently patching something that no longer needs patching.
    flat = re.sub(r"\s+", " ", text)
    for broken, _ in SOURCE_DEFECTS:
        if broken not in flat:
            raise AssertionError(
                f"expected source defect is gone: {broken!r}. "
                "The published PDF may have been fixed; review SOURCE_DEFECTS."
            )
    return text


def normalise(chunk):
    """Collapse whitespace, drop trailing artefacts, repair known defects."""
    chunk = re.sub(r"\s+", " ", chunk).strip()

    # Strip the publisher's trailing editorial footnote, e.g.
    # "*Changed by Section 1 of the 26th Amendment."
    #
    # This pattern is deliberately narrow. An earlier version matched any
    # trailing "*<Capital>...<period>" and destroyed 3,574 characters of real
    # constitutional text across four provisions, because several sections
    # carry an asterisk mid-text and the match ran from there to the end.
    # Article I Section 2 lost "the sole Power of Impeachment" that way, and
    # nothing failed loudly -- the corpus was simply missing law. The named
    # verbs plus the length guard below keep it to actual footnotes.
    match = EDITORIAL_FOOTNOTE.search(chunk)
    if match and len(match.group(0)) <= MAX_FOOTNOTE:
        chunk = chunk[:match.start()]

    chunk = re.sub(r"\s+\d{1,2}$", "", chunk)      # stray page number
    for broken, fixed in SOURCE_DEFECTS:
        chunk = chunk.replace(broken, fixed)
    return chunk.strip()


def parse(pdf_path=PDF_PATH):
    text = load_text(pdf_path)
    marks = list(HEADING.finditer(text))

    def body(start, end):
        return normalise(text[start:end])

    # Everything before the first heading is the Preamble.
    records = []
    preamble = body(text.find("We the People"), marks[0].start())
    if preamble:
        records.append(make("Preamble", "", "", preamble))

    kind = number = ""
    pending = ""      # text after a provision heading but before its first section
    for i, m in enumerate(marks):
        nxt = marks[i + 1] if i + 1 < len(marks) else None
        chunk = body(m.end(), nxt.start() if nxt else len(text))

        if m.group("article") or m.group("amendment"):
            if m.group("article"):
                kind, number = "Article", m.group("article_n")
            else:
                kind, number = "Amendment", m.group("amendment_n")

            # A sectioned provision opens with its ratification line. Left
            # alone that becomes a 60-character chunk of pure date, citable as
            # the whole amendment but containing none of its law, so it is
            # carried onto the first section instead.
            if nxt is not None and nxt.group("section"):
                pending = chunk
                continue
            pending = ""
            if chunk:
                records.append(make(kind, number, "", chunk))
        else:
            if pending:
                chunk = f"{pending} {chunk}".strip()
                pending = ""
            if chunk:
                records.append(make(kind, number, m.group("section_n"), chunk))

    return [c for r in records for c in split_clauses(r)]


def make(kind, number, section, text, clause="", title=None):
    # The source does not name its provisions. Titles come from us_titles.py and
    # are marked editorial so the interface can flag them as not from the source.
    if title is None:
        title = TITLES.get((kind, number, section), "")
    return {
        "country": "US",
        "type": kind,
        "number": number,
        "section": section,
        "clause": clause,
        "title": title,
        "title_source": "editorial" if title else "",
        # The title is prepended so it is embedded, not just stored: metadata is
        # not searched, and the title is what a user's phrasing resembles.
        "text": f"{title}. {text}" if title else text,
    }


def split_clauses(record):
    """Break an enumerated provision into one record per clause.

    Returns the original record unchanged if it is not one of the provisions
    listed in CLAUSE_TITLES. The clause count is asserted, because a silent
    miscount here would misnumber every citation after the error.
    """
    key = (record["type"], record["number"], record["section"])
    titles = CLAUSE_TITLES.get(key)
    if not titles:
        return [record]

    # Strip the section title that make() prepended; clauses carry their own.
    body = record["text"]
    if record["title"] and body.startswith(record["title"]):
        body = body[len(record["title"]):].lstrip(". ")

    pattern, merge_first = CLAUSE_SPLIT[key]
    parts = [p.strip() for p in re.split(pattern, body) if p.strip()]
    if merge_first:
        parts = [f"{parts[0]}; {parts[1]}"] + parts[2:]
    if len(parts) != len(titles):
        raise AssertionError(
            f"{key} split into {len(parts)} clauses, expected {len(titles)}"
        )

    prefix = CLAUSE_PREFIX[key]
    out = []
    for n, part in enumerate(parts, 1):
        title = f"{prefix}: {titles[n]}" if prefix else titles[n]
        out.append(make(record["type"], record["number"], record["section"],
                        part, clause=str(n), title=title))
    return out


def cite(r):
    out = f"{r['country']}, {r['type']}"
    if r["number"]:
        out += f" {r['number']}"
    if r["section"]:
        out += f", Section {r['section']}"
    if r.get("clause"):
        out += f", Clause {r['clause']}"
    return out


if __name__ == "__main__":
    import json
    from pathlib import Path

    records = parse()
    arts = {r["number"] for r in records if r["type"] == "Article"}
    amds = {r["number"] for r in records if r["type"] == "Amendment"}

    print(f"records      : {len(records)}")
    print(f"articles     : {len(arts)}")
    print(f"amendments   : {len(amds)}")
    print(f"corpus size  : {sum(len(r['text']) for r in records):,} chars")

    # Every provision must carry a title, or the retrieval bias fix is partial
    # for the ones that slipped through. Fail loudly rather than half-apply it.
    missing = [(r["type"], r["number"], r["section"]) for r in records if not r["title"]]
    if missing:
        raise AssertionError(f"{len(missing)} records have no title: {missing}")
    unused = set(TITLES) - {(r["type"], r["number"], r["section"]) for r in records}
    if unused:
        raise AssertionError(f"titles written for provisions that do not exist: {unused}")
    print(f"titles       : {len(records)} editorial, none missing, none unused")

    # Phrases that must survive cleanup. A cleanup rule that quietly eats real
    # text produces a corpus that looks fine and answers wrongly, which is how
    # "the sole Power of Impeachment" disappeared once already.
    must_contain = [
        (("Article", "I", "2"), "sole Power of Impeachment"),
        (("Article", "I", "3"), "sole Power to try all Impeachments"),
        (("Article", "I", "9"), "No Money shall be drawn from the Treasury"),
        (("Article", "III", "2"), "Trial of all Crimes"),
        (("Amendment", "I", ""), "abridging the freedom of speech"),
        (("Amendment", "XIV", "1"), "equal protection of the laws"),
    ]
    # Concatenated, because a split provision spans several clause records and
    # the phrase may live in any of them.
    index = {}
    for r in records:
        key = (r["type"], r["number"], r["section"])
        index[key] = index.get(key, "") + " " + r["text"]
    for key, phrase in must_contain:
        if phrase.lower() not in index.get(key, "").lower():
            raise AssertionError(f"{key} is missing required text: {phrase!r}")
    print(f"integrity    : {len(must_contain)} known phrases present")

    leftovers = {
        "editorial notes": len(re.findall(r"\(Note:", " ".join(r["text"] for r in records))),
        "running header": len(re.findall(r"C O N S T", " ".join(r["text"] for r in records))),
        "signature names": sum("Gunning Bedford" in r["text"] for r in records),
        "hyphen breaks": len(re.findall(r"\w-\s\w", " ".join(r["text"] for r in records))),
    }
    print("leftover noise:", leftovers)

    out = Path(PDF_PATH).parent / "data" / "us.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {out}")

    print("\nSAMPLE")
    for r in records[:2] + [r for r in records
                            if (r["type"], r["number"], r["section"]) in
                            {("Article", "I", "8"), ("Amendment", "I", ""), ("Amendment", "XIV", "1")}]:
        print(f"  {cite(r):<28} | {r['text'][:70]}...")
