#!/usr/bin/env python3
"""Audit monograph chapters against strict anti-AI-slop, title, notation, figure, and citation rules."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHAPTERS_DIR = ROOT / "chapters"
BIB_PATH = ROOT / "references.bib"

BANNED_HEADINGS = [
    r"motivation\s+and\s+problem\s+formulation",
    r"common\s+pitfalls",
    r"pitfalls\s+and\s+best\s+practices",
    r"key\s+takeaways",
    r"summary\s+and\s+wrap-?up",
    r"intuition\s+check",
    r"putting\s+it\s+all\s+together",
    r"real-?world\s+case\s+studies",
    r"industry\s+applications",
    r"diagnostic\s+probes",
    r"failure\s+modes",
    r"seminar\s+notes",
    r"critical\s+trade-?offs",
    r"deep\s+dive",
    r"^##\s+exercises\b",
    r"^##\s+laboratory\b",
    r"^##\s+conclusion\b",
    r"^##\s+summary\b",
]

BANNED_PHRASES = [
    r"\bdelve\s+into\b",
    r"\bgame-?changer\b",
    r"\bparadigm\s+shift\b",
    r"\blet'?s\s+dive\s+in\b",
    r"\bin\s+this\s+exciting\s+chapter\b",
    r"\bharness\s+the\s+power\s+of\b",
    r"\bpaves?\s+the\s+way\s+for\b",
    r"\bbridges?\s+the\s+gap\b",
    r"\bunlocks?\s+new\b",
    r"\brevolutionized\b",
    r"\brapidly\s+evolving\b",
    r"\bin\s+a\s+lab\s+meeting\b",
    r"\bimagine\s+we\s+are\b",
    r"\bit\s+is\s+worth\s+noting\b",
    r"\bcrucially,",
    r"\bremarkably,",
    r"\bnotably,",
]

OPENING_THROAT_CLEARING = [
    r"\bin\s+recent\s+years\b",
    r"\bhave\s+emerged\s+as\b",
    r"\bdespite\s+their\s+remarkable\b",
    r"\bin\s+this\s+chapter,?\s+we\b",
    r"\btransformer\s+architectures\s+have\b",
]


def load_bib_keys() -> set[str]:
    text = BIB_PATH.read_text(encoding="utf-8")
    return set(re.findall(r"@\w+\{([^,\s]+),", text))


def strip_heading_attrs(line: str) -> str:
    s = re.sub(r"^#+\s*", "", line).strip()
    s = re.sub(r"\s*\{[^}]*\}\s*$", "", s).strip()
    return s


def audit_chapter(path: Path, bib_keys: set[str]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    # Track whether we are inside a Quarto theorem/definition/example fenced div
    # (headings inside ::: {#thm-...} are theorem titles, still checked for & and triads)
    in_code = False
    in_div = False

    # 1. Check headings: banned titles, &, colon subtitles, triadic lists, word count
    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if re.match(r"^:::\s*\{", stripped):
            in_div = True
            continue
        if stripped == ":::":
            in_div = False
            continue

        if line.startswith("#"):
            low = line.lower()
            for pat in BANNED_HEADINGS:
                if re.search(pat, low):
                    errors.append(f"L{idx}: banned heading '{stripped}'")

            title = strip_heading_attrs(line)
            if "&" in title:
                errors.append(f"L{idx}: ampersand '&' forbidden in heading '{title}'")

            if not in_div:
                if ":" in title:
                    errors.append(f"L{idx}: colon subtitle forbidden in section heading '{title}'")
                if re.search(r",\s+[^,]+,\s+and\s+", title, flags=re.I):
                    errors.append(f"L{idx}: three-item parallel triad forbidden in heading '{title}'")
                word_count = len(title.split())
                if word_count > 7:
                    warnings.append(f"L{idx}: heading has {word_count} words (target 2-5): '{title}'")

    # 2. Check opening paragraph throat-clearing (first 15 lines)
    opening_block = "\n".join(lines[:15]).lower()
    for pat in OPENING_THROAT_CLEARING:
        if re.search(pat, opening_block):
            errors.append(f"Opening throat-clearing detected matching /{pat}/")

    # 3. Check banned AI filler phrases throughout prose (outside code blocks)
    in_code = False
    for idx, line in enumerate(lines, 1):
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        low = line.lower()
        for pat in BANNED_PHRASES:
            if re.search(pat, low):
                errors.append(f"L{idx}: banned AI filler phrase matching /{pat}/")

        # 3b. Check erroneous negative thin space before opening delimiter
        if re.search(r"\\!\\left[\(\[\{]", line):
            errors.append(f"L{idx}: erroneous '\\!\\left' spacing bug (remove '\\!')")

        # 3c. Check bare \epsilon instead of \varepsilon
        if re.search(r"\\epsilon(?![a-zA-Z])", line):
            errors.append(f"L{idx}: use '\\varepsilon' instead of '\\epsilon'")

        # 3d. Check broken parenthetical citations like (@key) without brackets
        if re.search(r"\(@(?!fig-|eq-|sec-|thm-|def-|prp-|lem-|cor-|exm-|tbl-)[a-zA-Z][a-zA-Z0-9_-]*\)", line):
            errors.append(f"L{idx}: broken parenthetical citation '(@key)'; use '[@key]'")

    # 4. Required monograph back-matter section
    if "## Bibliographic Notes" not in text:
        errors.append("missing required section '## Bibliographic Notes {.unnumbered}'")

    # 5. Check figure embeds exist as .tex, .pdf, and .svg
    fig_refs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    if len(fig_refs) < 3:
        warnings.append(f"only {len(fig_refs)} figure(s) embedded (target 3)")
    for ref in fig_refs:
        if ref.startswith("http"):
            continue
        target = (path.parent / ref).resolve()
        if target.suffix == "":
            for ext in (".tex", ".pdf", ".svg"):
                if not target.with_suffix(ext).exists():
                    errors.append(f"missing figure file {target.with_suffix(ext).relative_to(ROOT)}")
        elif not target.exists():
            errors.append(f"missing figure file {ref}")

    # 6. Check citation keys exist in references.bib
    prose_only = re.sub(r"```[\s\S]*?```", "", text)
    prose_only = re.sub(r"`[^`\n]+`", "", prose_only)
    cite_candidates = re.findall(r"(?<![A-Za-z0-9_\\])@([a-zA-Z][a-zA-Z0-9_-]*)", prose_only)
    crossref_prefixes = ("fig-", "eq-", "sec-", "thm-", "def-", "prp-", "lem-", "cor-", "exm-", "tbl-", "lst-")
    for key in sorted(set(cite_candidates)):
        if key.startswith(crossref_prefixes):
            continue
        if key not in bib_keys:
            errors.append(f"unknown citation key '@{key}' (not in references.bib)")

    # 7. Check balanced ::: fenced divs
    div_opens = len(re.findall(r"^:::\s*\{", text, flags=re.M))
    div_closes = len(re.findall(r"^:::\s*$", text, flags=re.M))
    if div_opens != div_closes:
        errors.append(f"unbalanced fenced divs: {div_opens} opens vs {div_closes} closes")

    # 8. Check Pandoc list-marker collision inside $$...$$
    in_math = False
    for idx, line in enumerate(lines, 1):
        s = line.strip()
        if s.startswith("$$"):
            if not in_math:
                if not (s.count("$$") >= 2 and len(s) > 2):
                    in_math = True
            else:
                in_math = False
        elif in_math and re.match(r"^\s*[-+*]\s+", line):
            errors.append(f"L{idx}: display math line starts with bare list marker; prefix with '{{}}'")

    # 9. Word count target
    words = len(text.split())
    if words < 3000:
        warnings.append(f"short chapter ({words} words; target 4,500-6,500)")

    return errors, warnings


def main(argv: list[str]) -> int:
    bib_keys = load_bib_keys()
    paths = [Path(p) for p in argv] if argv else sorted(CHAPTERS_DIR.glob("ch*.qmd"))
    if not paths:
        print("No chapters found.")
        return 0

    failed = 0
    for ch in paths:
        errs, warns = audit_chapter(ch, bib_keys)
        status = "FAIL" if errs else ("WARN" if warns else "OK")
        print(f"{status:5s} {ch.name}  (errors={len(errs)}, warnings={len(warns)})")
        for e in errs:
            print(f"  [ERROR] {e}")
        for w in warns:
            print(f"  [WARN]  {w}")
        if errs:
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
