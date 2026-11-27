#!/usr/bin/env python3
"""Post-build desk-reject checks for the manuscript (run after ``./run.sh``).

``check_submission.py`` audits the *sources* (banned claims, Nature title /
summary / body / subheading limits). This script audits the *build*:

* no table, figure or text line runs past the page (Overfull \\hbox / \\vbox in
  the LaTeX logs of the manuscript and the Supplementary Information);
* no undefined or multiply defined references, citations or labels, and no
  BibTeX warnings or errors;
* every cited key is printed (``main.bbl`` reconciled against the
  ``\\cite`` commands); unused ``.bib`` entries are reported as warnings;
* optionally (``--references``) every DOI / arXiv identifier in the printed
  reference list is registered in the DOI registry.

It is deliberately dependency-free (standard library only) and is the single
implementation used both locally and by ``.github/workflows/desk-reject.yml``.

    python check_submission.py && ./run.sh && python check_build.py
    python check_build.py --references        # adds the network check
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCUMENTS = ("main", "supplementary")

# LaTeX messages that indicate a broken or unfinished build.
LOG_PROBLEMS = {
    r"Overfull \\hbox": "text, table or figure wider than the page (overfull hbox)",
    r"Overfull \\vbox": "content taller than the page (overfull vbox)",
    r"LaTeX Warning: Citation `[^']*' .*undefined": "undefined citation",
    r"LaTeX Warning: Reference `[^']*' .*undefined": "undefined reference",
    r"LaTeX Warning: There were undefined references": "undefined references",
    r"LaTeX Warning: Label `[^']*' multiply defined": "multiply defined label",
    r"LaTeX Warning: Label\(s\) may have changed": "labels changed; rerun LaTeX",
    r"^! ": "LaTeX error",
}

DOI_HANDLE_API = "https://doi.org/api/handles/"
ARXIV_DOI_PREFIX = "10.48550/arXiv."


def log_findings(doc: str) -> list[str]:
    log = ROOT / f"{doc}.log"
    if not log.exists():
        return [f"{log.name}: missing -- run ./run.sh first"]
    findings = []
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    for number, line in enumerate(lines, start=1):
        for pattern, label in LOG_PROBLEMS.items():
            if re.search(pattern, line):
                size = re.search(r"\(([\d.]+)pt too (?:wide|high)\)", line)
                extra = f" by {size.group(1)}pt" if size else ""
                findings.append(f"{log.name}:{number}: {label}{extra}")
    return findings


def bibtex_findings() -> list[str]:
    blg = ROOT / "main.blg"
    if not blg.exists():
        return ["main.blg: missing -- run ./run.sh first"]
    findings = []
    for number, line in enumerate(blg.read_text(errors="replace").splitlines(), 1):
        if re.search(r"^Warning--|^I couldn't open|^---", line) or "error message" in line:
            findings.append(f"main.blg:{number}: BibTeX problem: {line.strip()}")
    return findings


def cited_keys() -> set[str]:
    keys: set[str] = set()
    sources = [ROOT / "main.tex", *(ROOT / "section").glob("*.tex")]
    for path in sources:
        text = re.sub(r"(?m)(?<!\\)%.*$", "", path.read_text(encoding="utf-8"))
        for group in re.findall(r"\\cite[a-z]*\{([^}]*)\}", text):
            keys.update(k.strip() for k in group.split(",") if k.strip())
    return keys


def bbl_entries() -> list[tuple[str, str]]:
    bbl = ROOT / "main.bbl"
    if not bbl.exists():
        return []
    entries = []
    for chunk in re.split(r"\\bibitem", bbl.read_text(encoding="utf-8"))[1:]:
        key = re.search(r"\]\{([^}]+)\}", chunk)
        if key:
            entries.append((key.group(1), chunk))
    return entries


def reconciliation_findings() -> list[str]:
    """Every cited key must be printed (BibTeX prints only cited entries, so the
    reverse -- printed but uncited -- cannot occur in main.bbl)."""
    entries = bbl_entries()
    if not entries:
        return ["main.bbl: missing or empty -- run ./run.sh first"]
    printed = {key for key, _ in entries}
    return [f"cited but not printed: {k}" for k in sorted(cited_keys() - printed)]


def unused_bib_entries() -> list[str]:
    """Entries in reference-data.bib that nothing cites (clutter, not an error)."""
    bib = (ROOT / "reference-data.bib").read_text(encoding="utf-8")
    defined = set(re.findall(r"(?m)^@\w+\{([^,\s]+),", bib))
    return sorted(defined - cited_keys())


def identifiers() -> list[tuple[str, str]]:
    """(key, DOI) for every printed reference that has a DOI or arXiv id."""
    found = []
    for key, chunk in bbl_entries():
        doi = re.search(r"doi\.org/(10\.[^}\s]+?)\}?\.?(?:\s|$)", chunk)
        arxiv = re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", chunk)
        if doi:
            found.append((key, doi.group(1).rstrip("}.")))
        elif arxiv:
            found.append((key, ARXIV_DOI_PREFIX + arxiv.group(1)))
    return found


def doi_registered(doi: str, attempts: int = 4) -> bool | None:
    """True/False if the DOI registry answers, None if it could not be reached.

    responseCode 1 = registered, 100 = handle not found. Network errors and
    rate limits are retried and then reported as *unknown*, never as missing.
    """
    url = DOI_HANDLE_API + urllib.parse.quote(doi)
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return json.load(response).get("responseCode") == 1
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return False
            if exc.code not in (429, 500, 502, 503, 504):
                return None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            pass
        time.sleep(5 * (attempt + 1))
    return None


def reference_findings() -> tuple[list[str], list[str], int]:
    """(errors, warnings, number_checked) for DOI/arXiv identifiers."""
    errors, warnings = [], []
    ids = identifiers()
    for key, doi in ids:
        state = doi_registered(doi)
        if state is False:
            errors.append(f"{key}: identifier {doi} is not registered (fabricated "
                          "or mistyped reference)")
        elif state is None:
            warnings.append(f"{key}: could not reach the DOI registry for {doi}")
        time.sleep(0.2)
    return errors, warnings, len(ids)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--references", action="store_true",
                        help="also check every DOI/arXiv id against the DOI registry "
                             "(needs network access)")
    args = parser.parse_args()

    failures: list[str] = []
    for doc in DOCUMENTS:
        failures += log_findings(doc)
    failures += bibtex_findings()
    failures += reconciliation_findings()

    warnings: list[str] = [
        f"reference-data.bib entry is never cited: {k}" for k in unused_bib_entries()
    ]
    checked = 0
    if args.references:
        errors, warnings, checked = reference_findings()
        failures += errors

    for item in warnings:
        print(f"WARNING: {item}", file=sys.stderr)
    if failures:
        print("Build audit failed:", file=sys.stderr)
        print("\n".join(f"- {item}" for item in failures), file=sys.stderr)
        return 1

    printed = len(bbl_entries())
    unreachable = sum("could not reach" in w for w in warnings)
    detail = (f", {checked - unreachable}/{checked} identifiers registered"
              if args.references else "")
    print(f"Build audit passed (0 overfull boxes, 0 undefined references, "
          f"{printed} references cited and printed{detail}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
