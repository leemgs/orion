#!/usr/bin/env python3
"""Fail when submission sources contain known draft-only claims or markers."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = [
    ROOT / "main.tex",
    ROOT / "supplementary.tex",
    *(ROOT / "section").glob("*.tex"),
    # Reviewers open the linked repository: its front pages must not claim more
    # than the manuscript does.
    ROOT / "README.md",
    ROOT.parent / "README.md",
    ROOT.parent / "code" / "README.md",
]

FORBIDDEN = {
    r"REVISION NOTE": "internal revision note",
    r"\bplaceholder\b": "placeholder text",
    r"\bMUST be recomputed\b": "unfinished measurement note",
    r"93\.4\\%": "unsupported classifier result",
    r"theta_B\s*(?:=|\\approx)\s*0\.4": "superseded theta_B value",
    r"\\theta_B\s*(?:=|\\approx)\s*0\.4": "superseded theta_B value",
    r"all five platforms": "unsupported five-platform claim",
    r"across five hardware": "unsupported five-platform claim",
    r"upon acceptance": "deferred data promise",
    r"reasonable request": "data-on-request wording",
    r"phase-like": "unsupported phase-transition framing",
    r"strategy rankings? invert": "unsupported strategy-inversion claim",
    r"overlap (?:boundary|crossover).{0,30}resolved": (
        "tautological overlap-boundary validation claim"
    ),
    r"\\rho W\\max\(0,1-R_C\)": "residency-only service-time lower bound",
}


def _rendered_words(tex: str) -> int:
    """Count rendered words: drop citations/labels, expand result macros."""
    expansions = {
        r"\NumAccel{}": "three",
        r"\GpuDevice{}": "Tesla T4",
        r"\AccelCapRatioMin": "1.23",
        r"\AccelCapRatioMax": "2.83",
        r"\times": "times",
    }
    tex = re.sub(r"(?m)%.*$", "", tex)
    tex = re.sub(r"\\(cite|label|ref|eqref|input|url|path|setstretch)\{[^}]*\}", " ", tex)
    for macro, rendered in expansions.items():
        tex = tex.replace(macro, rendered)
    tex = re.sub(r"\\[A-Za-z]+", " ", tex)
    tex = re.sub(r"[$\\{}~%_=]", " ", tex)
    return len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", tex))


def abstract_word_count(text: str) -> int:
    """Rendered words of the summary paragraph (citations excluded)."""
    match = re.search(r"\\abstract\{%(.*?)\n\}", text, flags=re.DOTALL)
    return _rendered_words(match.group(1)) if match else 0


def body_word_count() -> int:
    """Main text (no Methods): everything except floats and equations."""
    total = 0
    for name in ("010_introduction", "025_topical_sections", "060_conclusions"):
        tex = (ROOT / "section" / f"{name}.tex").read_text(encoding="utf-8")
        tex = re.sub(r"(?s)\\begin\{(table|figure|equation)\}.*?\\end\{\1\}", " ", tex)
        total += _rendered_words(tex)
    return total


# Limits per target journal (Article type). Current target: Nature
# Electronics (abstract ~150 words unreferenced, main text typically up to
# 3,500 words excluding abstract/Methods/references/legends, up to 6 display
# items, references typically up to 50, Introduction without heading -> a few
# short topical headings -> Conclusions -> Methods (subheadings) -> Data
# availability -> Code availability -> References). Earlier Nature
# Computational Science / Nature Communications limits are in git history.
JOURNALS = {
    "ne": {"name": "Nature Electronics", "title_max_words": None,
           "title_max_chars": None, "summary_max_words": 150, "summary_cited": False,
           "body_target": 3500, "body_max": 3500, "subheading_max": None,
           "ref_max": 50, "items_max": 6, "page_estimate": False, "structure": True},
}
J = JOURNALS["ne"]
TITLE_MAX_CHARS = 75
SUMMARY_MAX_WORDS = 200
BODY_TARGET_WORDS = 2500
BODY_MAX_WORDS = 3000
SUBHEADING_MAX_CHARS = 40
MAIN_REFERENCE_MAX = 50

# Printed-length estimate from the anchors in the Nature formatting guide:
#   6-page Article  = ~2,500 words (summary + body) + 4 modest display items
#   8-page Article  = ~4,300 words                   + 5-6 modest display items
#   one modest display item with its legend ~ 270 words; a large (multi-panel or
#   long) item ~ 600 words. Print length is at the editor's discretion; the
#   guide says physical-sciences papers do not normally exceed 6 printed pages
#   and biological/clinical/social-science papers 8.
MODEST_ITEM_WORDS = 270
LARGE_ITEM_WORDS = 600
LARGE_TABLE_ROWS = 8          # tables with more rows than this count as large
ANCHOR_6 = 2500 + 4 * MODEST_ITEM_WORDS
ANCHOR_8 = 4300 + 5.5 * MODEST_ITEM_WORDS
PAGES_NORMAL_MAX = 6          # physical sciences (stricter reading)
PAGES_HARD_MAX = 8
INITIAL_SUBMISSION_MAX_MB = 30


def display_item_words() -> tuple[int, int]:
    """(number of display items, their combined word-equivalent)."""
    count = equiv = 0
    for name in ("010_introduction", "025_topical_sections", "060_conclusions"):
        tex = (ROOT / "section" / f"{name}.tex").read_text(encoding="utf-8")
        for env in re.finditer(r"(?s)\\begin\{(table|figure)\}.*?\\end\{\1\}", tex):
            count += 1
            rows = env.group(0).count("\\\\")
            large = env.group(1) == "table" and rows > LARGE_TABLE_ROWS
            equiv += LARGE_ITEM_WORDS if large else MODEST_ITEM_WORDS
    return count, equiv


def estimated_print_pages(summary_words: int, body_words: int) -> tuple[float, int]:
    """Linear interpolation between the guide's 6- and 8-page anchors."""
    items, item_words = display_item_words()
    equivalent = summary_words + body_words + item_words
    pages = 6 + 2 * (equivalent - ANCHOR_6) / (ANCHOR_8 - ANCHOR_6)
    return pages, items



SUPPLEMENTARY = ("900_appendix",)
METHODS_FILE = "070_methods"


def reference_title_findings() -> list[str]:
    """NE requires titles of cited articles in the reference list."""
    bib = (ROOT / "reference-data.bib").read_text(encoding="utf-8")
    entries = re.findall(r"@\w+\{([^,\s]+),(.*?)\n\}", bib, flags=re.S)
    findings = []
    for key, body in entries:
        if not re.search(r"(?m)^\s*title\s*=", body):
            findings.append(f"reference-data.bib: {key} has no title (NE requires "
                            "article titles)")
    return findings


def structure_findings() -> list[str]:
    """Nature Electronics Article order: Introduction (no heading) -> short
    topical headings -> Conclusions (no subheadings) -> Methods (subheadings) ->
    Data availability -> Code availability -> References."""
    main_tex = re.sub(r"(?m)^\s*%.*$", "", (ROOT / "main.tex").read_text(encoding="utf-8"))
    order = [m.group(1).removesuffix(".tex")
             for m in re.finditer(r"\\input\{(?:\./)?section/([^}]+)\}", main_tex)]
    expected = ["001_title", "005_author_nature", "006_abstract_nature", "010_introduction",
                "025_topical_sections", "060_conclusions", METHODS_FILE,
                "080_data_availability", "085_code_availability", "095_reference_nature",
                "090_ack"]
    findings = []
    if order != expected:
        findings.append("main.tex: section order " + " -> ".join(order) +
                        " (NE Article: Introduction, topical headings, Conclusions, "
                        "Methods, Data availability, Code availability, References)")
    introduction = (ROOT / "section" / "010_introduction.tex").read_text(encoding="utf-8")
    if re.search(r"\\section\*?\{Introduction\}", introduction):
        findings.append("section/010_introduction.tex: NE Articles run the Introduction "
                        "without a heading")
    topical = (ROOT / "section" / "025_topical_sections.tex").read_text(encoding="utf-8")
    headings = re.findall(r"\\section\*?\{([^}]*)\}", topical)
    if len(headings) < 2:
        findings.append("section/025_topical_sections.tex: expected several short topical "
                        "headings (\\section*{...})")
    if any(h.strip().lower() == "results" for h in headings):
        findings.append("section/025_topical_sections.tex: NE Articles use short topical "
                        "headings, not a 'Results' heading")
    if re.search(r"\\subsection\*?\{", topical):
        findings.append("section/025_topical_sections.tex: use short top-level topical "
                        "headings (\\section*), not nested subsections")
    conclusions = (ROOT / "section" / "060_conclusions.tex").read_text(encoding="utf-8")
    if not re.search(r"\\section\*?\{Conclusions\}", conclusions):
        findings.append("section/060_conclusions.tex: missing \\section*{Conclusions}")
    if re.search(r"(?m)^\\(?:sub)?section\*?\{(?!Conclusions\})", conclusions):
        findings.append("section/060_conclusions.tex: Conclusions must not contain "
                        "subheadings")
    for name in ("080_data_availability", "085_code_availability"):
        text = (ROOT / "section" / f"{name}.tex").read_text(encoding="utf-8")
        if not re.search(r"\\section\*?\{", text):
            findings.append(f"section/{name}.tex: no section heading")
    methods = (ROOT / "section" / f"{METHODS_FILE}.tex").read_text(encoding="utf-8")
    if len(re.findall(r"\\subsection\*?\{", methods)) < 2:
        findings.append(f"section/{METHODS_FILE}.tex: Methods must be divided by topical "
                        "subheadings")
    for moved in ("Data availability", "Code availability"):
        if re.search(r"\\(sub)?section\*?\{" + moved + r"\}", methods):
            findings.append(f"section/{METHODS_FILE}.tex: '{moved}' must be a standalone "
                            "section after the Methods, not a Methods subsection")
    return findings


def main() -> int:
    global J
    import argparse
    ap = argparse.ArgumentParser(description="Audit manuscript sources against journal rules.")
    ap.add_argument("--journal", choices=sorted(JOURNALS), default="ne")
    J = JOURNALS[ap.parse_args().journal]
    jn = J["name"]
    failures: list[str] = []
    for path in SOURCES:
        text = path.read_text(encoding="utf-8")
        for pattern, label in FORBIDDEN.items():
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                line = text.count("\n", 0, match.start()) + 1
                failures.append(f"{path.relative_to(ROOT.parent)}:{line}: {label}")
    summary = (ROOT / "section" / "006_abstract_nature.tex").read_text(encoding="utf-8")
    words = abstract_word_count(summary)
    if words > J["summary_max_words"]:
        failures.append(f"section/006_abstract_nature.tex:1: abstract has "
                        f"{words} words ({jn} guideline: {J['summary_max_words']})")
    has_cite = "\\cite" in re.sub(r"(?m)%.*$", "", summary)
    if J["summary_cited"] and not has_cite:
        failures.append("section/006_abstract_nature.tex:1: Nature summary "
                        "paragraph must be referenced")
    if not J["summary_cited"] and has_cite:
        failures.append(f"section/006_abstract_nature.tex:1: {jn} abstract must not "
                        "contain references")

    title_tex = (ROOT / "section" / "001_title.tex").read_text(encoding="utf-8")
    title = re.search(r"\\title\{(.*?)\}\s*$", title_tex, flags=re.M | re.S)
    if title is None:
        failures.append("section/001_title.tex:1: no title found")
    elif J["title_max_chars"] and len(title.group(1)) > J["title_max_chars"]:
        failures.append(f"section/001_title.tex:1: title has {len(title.group(1))} characters "
                        f"({jn} limit: {J['title_max_chars']})")
    elif J["title_max_words"] and len(title.group(1).split()) > J["title_max_words"]:
        failures.append(f"section/001_title.tex:1: title has {len(title.group(1).split())} "
                        f"words ({jn} limit: {J['title_max_words']})")

    body = body_word_count()
    if body > J["body_max"]:
        failures.append(f"main text has {body} words ({jn}: ~{J['body_target']}; "
                        f"hard stop {J['body_max']})")

    for path in (ROOT / "section").glob("*.tex"):
        if path.name == "900_appendix.tex" or not J["subheading_max"]:
            continue
        for m in re.finditer(r"\\(?:sub)?section\*?\{([^}]*)\}", path.read_text(encoding="utf-8")):
            if len(m.group(1)) > J["subheading_max"]:
                failures.append(f"{path.relative_to(ROOT)}: subheading "
                                f"'{m.group(1)}' exceeds {J['subheading_max']} characters")

    bbl = ROOT / "main.bbl"
    if bbl.exists():
        n_refs = bbl.read_text(encoding="utf-8").count("\\bibitem")
        if n_refs > J["ref_max"]:
            failures.append(f"main.bbl: {n_refs} references ({jn} guideline: "
                            f"<= {J['ref_max']} in the main text)")
    pages, n_items = estimated_print_pages(words, body)
    if n_items > J["items_max"]:
        failures.append(f"{n_items} display items ({jn} limit: {J['items_max']})")
    if not J["page_estimate"]:
        pass
    elif pages > PAGES_HARD_MAX:
        failures.append(f"estimated {pages:.1f} printed pages (Nature: articles do not "
                        f"normally exceed {PAGES_HARD_MAX})")
    elif pages > PAGES_NORMAL_MAX:
        print(f"WARNING: estimated {pages:.1f} printed pages; the guide's norm is "
              f"{PAGES_NORMAL_MAX} for physical sciences, {PAGES_HARD_MAX} otherwise",
              file=sys.stderr)
    methods = (ROOT / "section" / f"{METHODS_FILE}.tex").read_text(encoding="utf-8")
    if not re.search(r"AI (coding )?(assistants?|tools?)", methods):
        failures.append("section/070_methods.tex: no AI-use disclosure. The repository "
                        "history shows AI assistants wrote code and text; Nature "
                        "Portfolio requires such use to be disclosed")
    main_tex = (ROOT / "main.tex").read_text(encoding="utf-8")
    if J.get("structure"):
        failures += structure_findings()
    failures += reference_title_findings()
    if not re.search(r"\\section\*\{Funding", main_tex):
        print("WARNING: no Funding statement (Nature requires one after Acknowledgements; "
              "state the funding, or that there was none)", file=sys.stderr)
    for pdf in ("main.pdf", "supplementary.pdf"):
        path = ROOT / pdf
        if path.exists() and path.stat().st_size > INITIAL_SUBMISSION_MAX_MB * 2**20:
            failures.append(f"{pdf} is larger than {INITIAL_SUBMISSION_MAX_MB} MB "
                            "(initial-submission file limit)")
    print(f"[{jn}] {n_items} display items | ", end="")
    if J["page_estimate"]:
        print(f"estimated printed length ~{pages:.1f} pages | ", end="")
    tw = len(title.group(1).split()) if title else "?"
    tc = len(title.group(1)) if title else "?"
    print(f"title {tw} words/{tc} chars | abstract {words} words | main text {body} words")
    if failures:
        print("Submission-source audit failed:", file=sys.stderr)
        print("\n".join(f"- {item}" for item in failures), file=sys.stderr)
        return 1
    print(f"Submission-source audit passed ({len(SOURCES)} files checked).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
