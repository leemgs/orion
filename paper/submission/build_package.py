#!/usr/bin/env python3
"""Assemble the Nature Electronics upload packages from the built PDFs.

Two archives are produced at the repository root:

* ``orion_NatureElectronics_submission.zip`` — the review package:
  manuscript PDF, Supplementary Information PDF, NE cover letter (PDF and Markdown),
  the figure files at submission resolution, and the LaTeX/pdfLaTeX sources.
* ``NE_upload_files.zip`` — the flat set of files a submission portal asks for
  (manuscript, SI, cover letter, figures).

Nothing is generated from thin air: both archives are copies of files in this
checkout, so the package always matches the committed sources. Run ``paper/run.sh``
first so ``main.pdf`` and ``supplementary.pdf`` are current.

The cover-letter PDF is rendered from ``submission/cover_letter.md`` when
reportlab is installed; without it the Markdown letter is packaged alone and a
warning is printed (the portal also accepts pasted text).

Usage::

    python paper/submission/build_package.py
"""

from __future__ import annotations

import html
import re
import sys
import tempfile
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
REPO = PAPER.parent
SUB = PAPER / "submission"
LETTER_MD = SUB / "cover_letter_NE.md"

REQUIRED = (PAPER / "main.pdf", PAPER / "supplementary.pdf", LETTER_MD)
SOURCES = sorted((PAPER / "section").glob("*.tex")) + [
    PAPER / "main.tex", PAPER / "supplementary.tex", PAPER / "sn-jnl.cls",
    PAPER / "reference-data.bib", PAPER / "run.sh", PAPER / "check_submission.py",
    PAPER / "check_build.py",
    *sorted(PAPER.glob("generated_*.tex")),
]
FIGURES = (PAPER / "figures" / "orion_design_law.png",
           PAPER / "figures" / "orion_hardware_context.png",
           PAPER / "figures" / "orion_disk_tier.png")
FIGURE_NAMES = ("Figure1_design_law.png", "Figure2_hardware_context.png",
                "Figure3_two_tier_decoding.png")

README_TEXT = """ORION — submission package
=========================

Manuscript: "Separating memory capacity from data movement in neural network
inference"
Target journal: Nature Electronics (Article)
Publishing route: traditional subscription (no article processing charge)

Contents
--------
Manuscript_Lim_NatureElectronics.pdf            compiled manuscript (review copy)
Supplementary_Information.pdf                   derivations, assumptions,
                                                sensitivity table, reproduction
Cover_Letter_NE.pdf / Cover_Letter_NE.md        NE cover letter
Figure1_design_law.png                          Fig. 1 (measured design law, four panels)
Figure2_hardware_context.png                    Fig. 2 (analytical context with
                                                measured T4 anchor)
Figure3_two_tier_decoding.png                   Fig. 3 (two-tier decoding)
source/                                         LaTeX sources, class file,
                                                bibliography, figures, build scripts

Data and code: https://github.com/leemgs/orion
The figures are also embedded in the manuscript PDF. No figure contains
photographic data; Fig. 1 is generated from committed measured records and
labelled literature/datasheet constants.
"""


def render_letter_pdf(markdown: str, out: Path) -> bool:
    """Render the cover letter Markdown to a simple, readable PDF."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    except ImportError:
        return False

    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontName="Times-Roman",
                          fontSize=11, leading=14, spaceAfter=5)
    head = ParagraphStyle("head", parent=body, fontName="Times-Bold", fontSize=14,
                          leading=18, spaceAfter=8)
    story = []
    for block in re.split(r"\n\s*\n", markdown):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        if lines[0].startswith("#"):
            style, text = head, " ".join(lines)[1:].lstrip("# ")
        else:
            style, text = body, " ".join(lines)
        text = text.replace("---", "")
        text = html.escape(text)
        text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
        text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
        story.append(Paragraph(text, style))
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=25 * mm,
                            rightMargin=25 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
                            title="Cover letter — Nature Electronics",
                            author="Geunsik Lim")
    doc.build(story)
    return True


def add_tree(archive: zipfile.ZipFile, files, root: Path, prefix: str = "") -> None:
    for path in files:
        if path.exists():
            archive.write(path, arcname=f"{prefix}{path.relative_to(root)}")


def main() -> int:
    missing = [str(p.relative_to(REPO)) for p in REQUIRED if not p.exists()]
    if missing:
        print("missing required files (build the PDFs first with paper/run.sh): "
              + ", ".join(missing), file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        letter_pdf = tmpdir / "Cover_Letter.pdf"
        have_pdf = render_letter_pdf(LETTER_MD.read_text(encoding="utf-8"), letter_pdf)
        if not have_pdf:
            print("WARNING: reportlab is not installed; packaging the cover letter "
                  "as Markdown only", file=sys.stderr)

        review = REPO / "orion_NatureElectronics_submission.zip"
        with zipfile.ZipFile(review, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(PAPER / "main.pdf", "Manuscript_Lim_NatureElectronics.pdf")
            z.write(PAPER / "supplementary.pdf", "Supplementary_Information.pdf")
            z.write(LETTER_MD, "Cover_Letter_NE.md")
            if have_pdf:
                z.write(letter_pdf, "Cover_Letter_NE.pdf")
            z.write(FIGURES[0], "figures/" + FIGURE_NAMES[0])
            z.write(FIGURES[1], "figures/Figure2_hardware_context.png")
            z.write(FIGURES[2], "figures/Figure3_two_tier_decoding.png")
            clock_fig = PAPER / "figures" / "orion_clock_law.png"
            if clock_fig.exists():
                z.write(clock_fig, "figures/orion_clock_law.png")
            for extra in (SUB / "gpu_energy_r7_protocol.md", SUB / "abstract_NE.txt",
                          SUB / "NE_SUBMISSION_CHECKLIST.md",
                          SUB / "ERRATA.md",
                          SUB / "portal_submission_guide_NE.md"):
                if extra.exists():
                    z.write(extra, "source/paper/submission/" + extra.name)
            add_tree(z, SOURCES, PAPER, prefix="source/paper/")
            z.writestr("README.txt", README_TEXT)

        upload = REPO / "NE_upload_files.zip"
        with zipfile.ZipFile(upload, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(PAPER / "main.pdf", "Manuscript_Lim_NatureElectronics.pdf")
            z.write(PAPER / "supplementary.pdf", "Supplementary_Information.pdf")
            if have_pdf:
                z.write(letter_pdf, "Cover_Letter_NE.pdf")
            else:
                z.write(LETTER_MD, "Cover_Letter_NE.md")
            z.write(FIGURES[0], FIGURE_NAMES[0])
            z.write(FIGURES[1], "Figure2_hardware_context.png")
            z.write(FIGURES[2], "Figure3_two_tier_decoding.png")

    for path in (review, upload):
        size = path.stat().st_size / 2**20
        print(f"wrote {path.name} ({size:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
