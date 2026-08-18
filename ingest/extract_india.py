"""
India ingestion: turn the Constitution of India PDF into article-level records.

The source PDF prints article titles as notes in the OUTER margin, so the margin
flips sides on facing pages. It also carries running headers, footnotes, and
superscript footnote markers that text extraction flattens into the body
(this is why "2A" comes out as "32A" and "[SOVEREIGN" as "1[SOVEREIGN").

Font size separates these cleanly:
    10.0        body text
     8.0        marginal titles, running headers, and footnote text
    12.0/11.0   Part headings
     7.5        footnotes
     5.8/4.7    superscript footnote markers  <- the "32A" culprit

A title is matched to its article by vertical position: the first line of a
margin note sits level with the line that opens the article.
"""

import re
from dataclasses import dataclass, field

import pdfplumber

PDF_PATH = r"c:\Users\Abhinav\OneDrive\Desktop\AI 0-1\constitution_of_india.pdf"

BODY_SIZE, SIDE_SIZE, SIZE_TOL = 10.0, 8.0, 0.3
HEADER_BOTTOM = 55        # running header and page number sit above this
MARGIN_EDGE = 90          # odd pages: margin column ends here
MARGIN_START = 265        # even pages: margin column begins here
LINE_TOL = 3              # words within this many points share a line
TITLE_GAP = 15            # a gap larger than this ends a margin note
TITLE_ABOVE, TITLE_BELOW = 2, 14   # a note sits level with, or just under,
                                   # the body line that opens its article
FOOTNOTE_ZONE = 0.45      # the footnote block starts below this fraction of the page
FOOTNOTE_WIDTH = 120      # ...and its lines run wide, unlike narrow margin notes
FOOTNOTE_MIN_SIZE = 7.2   # below this are superscript marks (4.7/5.8) and the
                          # small caps of CHAPTER headings (7.0), neither of
                          # which starts a footnote block

# "20.", "21A.", "243ZG.", and the hyphenated forms the Constitution uses so a
# suffix is not misread as a numeral or a zero: "243-I.", "243Z-O.", "371-I.".
# Any of these may be preceded by footnote asterisks or an amendment bracket.
ARTICLE_START = re.compile(r"^[*\s]*\[?\s*(\d{1,3}[A-Z]{0,2}(?:-[A-Z])?)\s*\.")

# A repealed article carries no margin note; its title is printed inline in
# brackets instead: "31. [Compulsory acquisition of property.] Rep. by ..."
INLINE_TITLE = re.compile(r"^\[?\s*\d{1,3}[A-Z]{0,2}\s*\.\s*\[\s*([^\]]+?)\s*\]")


@dataclass
class Line:
    page: int
    top: float
    text: str


@dataclass
class Article:
    number: str
    title: str = ""
    lines: list = field(default_factory=list)

    @property
    def text(self):
        # Leading asterisks are footnote references, not part of the provision.
        # Square brackets are kept: they mark text substituted by amendment.
        body = re.sub(r"^\*+", "", " ".join(self.lines).strip())
        return dehyphenate(body).strip()


def dehyphenate(text):
    """Rejoin words split across a line break ("Sen- ate" -> "Senate")."""
    return re.sub(r"(\w)-\s+(\w)", r"\1\2", text)


def group_lines(words):
    """Cluster words into visual lines, tolerating small baseline jitter."""
    out = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if out and abs(w["top"] - out[-1][0]) <= LINE_TOL:
            out[-1][1].append(w)
        else:
            out.append([w["top"], [w]])
    for top, row in out:
        row.sort(key=lambda w: w["x0"])
        yield top, row, min(w["x0"] for w in row), max(w["x1"] for w in row)


def read_page(page, index):
    """Return (body_lines, title_notes) for one page.

    Headers, footnotes, Part headings and superscript markers are dropped.
    """
    words = [w for w in page.extract_words(extra_attrs=["size"])
             if w["top"] >= HEADER_BOTTOM]

    # Footnotes occupy a block at the foot of the page, set smaller than the
    # body. Size alone is not enough to find it, because superscript markers
    # are the same size and appear inside body text. Width is: footnote lines
    # run the full measure, whereas margin notes stay narrow. Locating the top
    # of that block lets us keep low-sitting titles and still drop short
    # footnote tails such as "1-3-1975)." that fall inside the margin column.
    # Two things must stay out of this measurement, because both would sit on a
    # line with a margin note and make it look page-wide:
    #   - superscript marks, since an article substituted by amendment opens
    #     with one ("74. [(1) There shall be...")
    #   - CHAPTER headings, whose small caps extract as "HAPTER HE NION UDICIARY"
    # Either one costs every title below it on the page.
    small = [w for w in words
             if FOOTNOTE_MIN_SIZE < w["size"] < BODY_SIZE - SIZE_TOL]
    footnote_top = min(
        (top for top, _, x0, x1 in group_lines(small)
         if top > page.height * FOOTNOTE_ZONE and x1 - x0 > FOOTNOTE_WIDTH),
        default=page.height,
    )

    body_words, side_words = [], []
    for w in words:
        if abs(w["size"] - BODY_SIZE) < SIZE_TOL:
            body_words.append(w)
        elif abs(w["size"] - SIDE_SIZE) < SIZE_TOL and w["top"] < footnote_top:
            side_words.append(w)

    body = [Line(index, top, " ".join(w["text"] for w in row))
            for top, row, _, _ in group_lines(body_words)]

    # Size 8.0 is used for BOTH marginal titles and footnote text. Horizontal
    # extent separates them: a title stays inside the narrow margin column,
    # footnote text runs the full width of the page.
    on_left = index % 2 == 1
    margin = []
    for top, row, x0, x1 in group_lines(side_words):
        if (x1 <= MARGIN_EDGE) if on_left else (x0 >= MARGIN_START):
            margin.append(Line(index, top, " ".join(w["text"] for w in row)))

    # Consecutive margin lines form one note; a large vertical gap starts a new one.
    notes = []
    for line in margin:
        if notes and line.top - notes[-1][1] <= TITLE_GAP:
            notes[-1][2].append(line.text)
            notes[-1][1] = line.top
        else:
            notes.append([line.top, line.top, [line.text]])
    return body, [Line(index, first, " ".join(parts)) for first, _, parts in notes]


def parse(pdf_path=PDF_PATH):
    body, notes = [], []
    with pdfplumber.open(pdf_path) as pdf:
        for index, page in enumerate(pdf.pages):
            b, n = read_page(page, index)
            body.extend(b)
            notes.extend(n)

    # Index notes by (page, rounded y) so an article can find its own title.
    by_pos = {}
    for n in notes:
        by_pos.setdefault(n.page, []).append(n)

    # Anything before article 1 is the Preamble.
    preamble = Article(number="", title="Preamble")

    articles, current, skipped = [], preamble, []
    for line in body:
        m = ARTICLE_START.match(line.text)
        # Article numbers only ever move forward; anything else is a false hit
        # (a numbered clause, a year, a cross-reference).
        if m and (current is preamble or sort_key(m.group(1)) > sort_key(current.number)):
            current = Article(number=m.group(1))
            current.title = find_title(by_pos.get(line.page, []), line.top)
            articles.append(current)
        elif m:
            skipped.append((line.page, line.text[:60]))
        current.lines.append(line.text)

    for a in articles:
        if not a.title:
            m = INLINE_TITLE.match(a.text)
            if m:
                a.title = m.group(1)
    return preamble, articles, skipped


def find_title(page_notes, top):
    """The margin note set level with, or just below, this body line."""
    for n in page_notes:
        if -TITLE_ABOVE <= n.top - top <= TITLE_BELOW:
            return n.text
    return ""


def sort_key(number):
    """Order article numbers so 21 < 21A < 22 and 243H < 243-I < 243J.

    The hyphen is only a reading aid, so it is ignored when ordering.
    """
    m = re.match(r"(\d+)([A-Z]*)", number.replace("-", ""))
    return (int(m.group(1)), m.group(2))


def to_records(preamble, articles):
    """Emit chunks in the project's metadata schema.

    The title is stored as metadata AND prepended to the text. Metadata is not
    embedded, so a title kept only there would be invisible to search -- and
    "Protection of life and personal liberty" is close to how a user actually
    phrases the question.
    """
    records = []
    for kind, a in [("Preamble", preamble)] + [("Article", x) for x in articles]:
        title = a.title.rstrip(". ")
        records.append({
            "country": "India",
            "type": kind,
            "number": a.number,
            "section": "",          # India has no section level below the article
            "clause": "",           # ...nor a clause level in these records
            "title": title,
            # These titles are printed in the source document's own margins,
            # unlike the US ones which had to be written for this project.
            "title_source": "source" if title else "",
            "text": f"{title}. {a.text}" if title else a.text,
        })
    return records


if __name__ == "__main__":
    import json
    from pathlib import Path

    preamble, articles, skipped = parse()
    untitled = [a.number for a in articles if not a.title]

    print(f"articles found          : {len(articles)}")
    print(f"rejected article-starts : {len(skipped)}")
    print(f"articles with no title  : {len(untitled)}  {untitled}")

    records = to_records(preamble, articles)
    out = Path(PDF_PATH).parent / "data" / "india.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nwrote {len(records)} records to {out}")
    print(f"corpus size: {sum(len(r['text']) for r in records):,} chars")
    print("\nSAMPLE RECORDS")
    for r in [records[0]] + [r for r in records if r["number"] in ("21", "21A", "243-I")]:
        print(f"  {r['type']:>8} {r['number']:<7} | {r['title'][:52]}")
        print(f"           {r['text'][:88]}...")
