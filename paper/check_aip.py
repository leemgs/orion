#!/usr/bin/env python3
"""Single-file (AIP-style) TeX dry-run readiness check for the manuscript.

Nature Electronics asks, at the accepted-in-principle stage, for a single TeX
file with the journal class and the bibliography as an inline ``.bbl`` copy.
This script performs that conversion **as a dry run** without touching the
existing multi-file build:

  * expand every ``\\input{...}`` recursively into one document;
  * replace ``\\bibliographystyle``/``\\bibliography`` with the contents of the
    already-built ``main.bbl`` (``thebibliography`` environment);
  * copy ``sn-jnl.cls`` next to the single file;
  * assert that no ``\\input``, ``\\include`` or ``\\bibliography`` remains and
    that the number of ``\\bibitem`` entries matches ``main.bbl``;
  * optionally (``--compile``) run ``pdflatex`` on the single file in a temporary
    directory and assert that a PDF is produced.

    python paper/check_aip.py                # static dry run, exit 0 on success
    python paper/check_aip.py --compile      # also compile the single file
    python paper/check_aip.py --out paper/aip_dryrun/main_single.tex
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT_RE = re.compile(r"\\input\{([^}]+)\}")
BIB_RE = re.compile(r"\\bibliographystyle\{[^}]*\}|\\bibliography\{[^}]*\}")


def _resolve_input(name: str) -> Path:
    candidate = (ROOT / name).resolve()
    if candidate.suffix != ".tex":
        candidate = candidate.with_suffix(candidate.suffix + ".tex")
    if not candidate.exists():
        raise FileNotFoundError(f"\\input target not found: {name}")
    return candidate


def expand(text: str, depth: int = 0) -> str:
    if depth > 20:
        raise RuntimeError("recursive \\input expansion is too deep")
    out = []
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith("%") or "\\input{" not in line:
            out.append(line)
            continue

        def _sub(match: re.Match) -> str:
            return expand(_resolve_input(match.group(1)).read_text(encoding="utf-8"),
                          depth + 1)

        out.append(INPUT_RE.sub(_sub, line))
    return "".join(out)


def build_single_tex() -> tuple[str, int]:
    main = (ROOT / "main.tex").read_text(encoding="utf-8")
    expanded = expand(main)
    bbl_path = ROOT / "main.bbl"
    if not bbl_path.exists():
        raise FileNotFoundError("main.bbl is missing -- run ./run.sh first")
    bbl = bbl_path.read_text(encoding="utf-8")
    n_bibitems = bbl.count("\\bibitem")
    if not BIB_RE.search(expanded):
        raise RuntimeError("no \\bibliography command found to replace")
    single = BIB_RE.sub(
        lambda m: bbl if m.group(0).startswith("\\bibliography{") else "",
        expanded)
    return single, n_bibitems


def check_static(single: str, n_bibitems: int) -> list[str]:
    findings = []
    if "\\input{" in re.sub(r"(?m)^\s*%.*$", "", single):
        findings.append("single file still contains \\input{...}")
    if "\\include{" in re.sub(r"(?m)^\s*%.*$", "", single):
        findings.append("single file still contains \\include{...}")
    if re.search(r"\\bibliography(?:style)?\{", re.sub(r"(?m)^\s*%.*$", "", single)):
        findings.append("single file still calls \\bibliography")
    if "\\begin{thebibliography}" not in single:
        findings.append("single file has no inline thebibliography")
    if single.count("\\bibitem") != n_bibitems:
        findings.append(
            f"inlined \\bibitem count {single.count('\\bibitem')} != "
            f"main.bbl {n_bibitems}")
    cls = ROOT / "sn-jnl.cls"
    if not cls.exists():
        findings.append("sn-jnl.cls is missing")
    return findings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args(argv)

    single, n_bibitems = build_single_tex()
    findings = check_static(single, n_bibitems)
    if findings:
        for finding in findings:
            print(f"FAIL: {finding}")
        return 1
    print(f"AIP dry-run single file OK: {len(single.splitlines())} lines, "
          f"{n_bibitems} inlined \\bibitem entries")

    target_dir = args.out.parent if args.out else Path(tempfile.mkdtemp())
    target_dir.mkdir(parents=True, exist_ok=True)
    target = args.out or (target_dir / "main_single.tex")
    target.write_text(single, encoding="utf-8")
    shutil.copy2(ROOT / "sn-jnl.cls", target_dir / "sn-jnl.cls")
    figures_src = ROOT / "figures"
    if figures_src.exists():
        shutil.copytree(figures_src, target_dir / "figures", dirs_exist_ok=True)
    print(f"wrote {target}")

    if args.compile:
        for run in range(2):
            proc = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                 target.name],
                cwd=target_dir, capture_output=True, text=True)
            if proc.returncode != 0:
                print(proc.stdout[-3000:])
                print(proc.stderr[-1000:])
                print("FAIL: pdflatex on the single file failed")
                return 1
        pdf = target_dir / (target.stem + ".pdf")
        if not pdf.exists() or pdf.stat().st_size < 10_000:
            print("FAIL: single-file compile produced no PDF")
            return 1
        print(f"single-file compile OK: {pdf} ({pdf.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
