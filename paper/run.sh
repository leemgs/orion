#!/bin/bash
set -e

# Resolve all manuscript paths relative to this script so the documented
# `./paper/run.sh` invocation also works from the repository root.
cd "$(dirname "$0")"

# Usage:
#   ./run.sh                → build main.pdf + supplementary.pdf (review copy:
#                             reference URLs are printed so reviewers can open
#                             each cited paper directly)
#   ./run.sh --submission   → same build, but the url={...} fields in
#                             reference-data.bib are stripped before bibtex,
#                             so no URLs appear in the reference section.
#                             (\url{} inside note/howpublished — i.e. web
#                             resources whose URL *is* the reference — is kept.)
#
# main.tex is the single entry file, built on the Springer Nature template
# for the Nature Computational Science submission. See README.md §4 / §8.

MAIN="main"
BIB="reference-data.bib"

if [[ "${1:-}" == "--submission" ]]; then
  echo "[submission mode] stripping url={...} fields from ${BIB}..."
  cp "${BIB}" "${BIB}.orig"
  trap 'mv -f "${BIB}.orig" "${BIB}"; echo "[submission mode] restored ${BIB}"' EXIT
  perl -i -ne 'print unless /^\s*url\s*=\s*\{[^}]*\},?\s*$/' "${BIB}"
fi

echo "[1/5] pdflatex (first pass) — ${MAIN}..."
pdflatex -interaction=nonstopmode "${MAIN}.tex"

echo "[2/5] bibtex..."
bibtex "${MAIN}"

echo "[3/5] pdflatex (second pass)..."
pdflatex -interaction=nonstopmode "${MAIN}.tex"

echo "[4/5] pdflatex (final pass)..."
pdflatex -interaction=nonstopmode "${MAIN}.tex"

# One extra pass guarantees label/reference stability across TeX Live versions
# whose pagination differs slightly from the machine the PDFs were built on.
echo "[5/5] pdflatex (label-stability pass)..."
pdflatex -interaction=nonstopmode "${MAIN}.tex"

echo "Done: ${MAIN}.pdf"

# Supplementary Information (separate Nature Electronics submission file)
SUPP="supplementary"
echo "[SI] building ${SUPP}.pdf..."
pdflatex -interaction=nonstopmode "${SUPP}.tex"
pdflatex -interaction=nonstopmode "${SUPP}.tex"
pdflatex -interaction=nonstopmode "${SUPP}.tex"

echo "Done: ${SUPP}.pdf"
