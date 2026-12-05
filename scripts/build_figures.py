#!/usr/bin/env python3
"""Compile standalone TikZ .tex figures into vector PDF, vector SVG, and preview PNG."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIG_ROOT = ROOT / "figures"
PREVIEW_ROOT = ROOT / "build" / "figure_previews"


def compile_figure(tex_path: Path, force: bool = False) -> tuple[bool, str]:
    pdf_path = tex_path.with_suffix(".pdf")
    svg_path = tex_path.with_suffix(".svg")
    rel = tex_path.relative_to(FIG_ROOT)
    png_path = PREVIEW_ROOT / rel.with_suffix(".png")
    png_path.parent.mkdir(parents=True, exist_ok=True)

    style_mtime = (ROOT / "styles" / "tikz-styles.tex").stat().st_mtime
    src_mtime = max(tex_path.stat().st_mtime, style_mtime)
    if (
        not force
        and pdf_path.exists()
        and svg_path.exists()
        and png_path.exists()
        and min(pdf_path.stat().st_mtime, svg_path.stat().st_mtime, png_path.stat().st_mtime) >= src_mtime
    ):
        return True, f"UP-TO-DATE  {rel}"

    with tempfile.TemporaryDirectory(prefix="tikz_") as tmpdir:
        tmp = Path(tmpdir)
        # Compile with CWD = tex_path.parent so relative \input{../../styles/tikz-styles.tex} resolves
        cmd = [
            "pdflatex",
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-output-directory={tmp}",
            tex_path.name,
        ]
        res = subprocess.run(cmd, cwd=tex_path.parent, capture_output=True, text=True)
        compiled_pdf = tmp / tex_path.with_suffix(".pdf").name
        if res.returncode != 0 or not compiled_pdf.exists():
            tail = "\n".join((res.stdout + "\n" + res.stderr).splitlines()[-30:])
            return False, f"FAIL (pdflatex) {rel}\n{tail}"

        shutil.copy2(compiled_pdf, pdf_path)

        # Convert PDF -> SVG via pdf2svg (embeds crisp vector paths, browser-font-independent)
        res_svg = subprocess.run(
            ["pdf2svg", str(pdf_path), str(svg_path)],
            capture_output=True,
            text=True,
        )
        if res_svg.returncode != 0 or not svg_path.exists():
            return False, f"FAIL (pdf2svg) {rel}\n{res_svg.stderr}"

        # Render preview PNG at 200 DPI for visual inspection
        png_prefix = tmp / "preview"
        res_png = subprocess.run(
            ["pdftoppm", "-png", "-r", "200", "-singlefile", str(pdf_path), str(png_prefix)],
            capture_output=True,
            text=True,
        )
        rendered_png = tmp / "preview.png"
        if res_png.returncode != 0 or not rendered_png.exists():
            return False, f"FAIL (pdftoppm) {rel}\n{res_png.stderr}"
        shutil.copy2(rendered_png, png_path)

    return True, f"BUILT       {rel}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile TikZ figures to PDF, SVG, and preview PNG.")
    parser.add_argument("--chapter", help="Chapter subdirectory name, e.g. ch08", default=None)
    parser.add_argument("--force", action="store_true", help="Force rebuild even if up to date")
    args = parser.parse_args()

    search_dir = FIG_ROOT / args.chapter if args.chapter else FIG_ROOT
    tex_files = sorted(search_dir.rglob("*.tex"))
    if not tex_files:
        print(f"No .tex figures found under {search_dir}")
        return 0

    failures = []
    for tex in tex_files:
        ok, msg = compile_figure(tex, force=args.force)
        print(msg)
        if not ok:
            failures.append(tex)

    if failures:
        print(f"\nERROR: {len(failures)} figure(s) failed to compile.", file=sys.stderr)
        return 1
    print(f"\nOK: {len(tex_files)} figure(s) verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
