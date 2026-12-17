"""Render docs/handoff-brief.md to docs/handoff-brief.pdf with matplotlib (no extra dependencies).

    python scripts/export_brief.py

The Markdown file is the source of record; this script is only a deterministic PDF export for
working-party hand-off. It renders paragraphs, bullets, numbered items, headings and simple
inline code/emphasis by stripping Markdown markers.
"""
from __future__ import annotations

import pathlib
import re
import textwrap

import matplotlib
matplotlib.use("pdf")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/handoff-brief.md"
TARGET = ROOT / "docs/handoff-brief.pdf"


def clean(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return text


def parse(md: str) -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    para: list[str] = []

    def flush():
        if para:
            blocks.append(("p", " ".join(x.strip() for x in para)))
            para.clear()

    for raw in md.splitlines():
        line = raw.rstrip()
        if not line.strip():
            flush()
        elif line.startswith("# "):
            flush(); blocks.append(("h1", line[2:].strip()))
        elif line.startswith("## "):
            flush(); blocks.append(("h2", line[3:].strip()))
        elif line.startswith("### "):
            flush(); blocks.append(("h3", line[4:].strip()))
        elif line.startswith("- "):
            flush(); blocks.append(("bullet", line[2:].strip()))
        elif re.match(r"^\d+\. ", line):
            flush(); blocks.append(("bullet", line))
        else:
            para.append(line)
    flush()
    return blocks


def main() -> int:
    blocks = parse(SOURCE.read_text())
    width, height = 8.27, 11.69
    fig = plt.figure(figsize=(width, height))
    top, bottom = height - 0.75, 0.72
    y = top
    page_no = 1

    def new_page():
        nonlocal fig, y, page_no
        fig.text(0.62, 0.35, f"TabPFN-3.5 loss-reserving hand-off brief  ·  {page_no}", fontsize=7.5, color="0.35")
        pdf.savefig(fig)
        plt.close(fig)
        page_no += 1
        fig = plt.figure(figsize=(width, height))
        y = top

    with PdfPages(TARGET) as pdf:
        for kind, text in blocks:
            text = clean(text)
            if kind == "h1":
                size, weight, step, indent = 18, "bold", 0.44, 0.0
                lines = textwrap.wrap(text, 46)
            elif kind == "h2":
                size, weight, step, indent = 12.5, "bold", 0.32, 0.0
                lines = textwrap.wrap(text, 68)
            elif kind == "h3":
                size, weight, step, indent = 10.5, "bold", 0.26, 0.0
                lines = textwrap.wrap(text, 78)
            elif kind == "bullet":
                size, weight, step, indent = 9.4, "normal", 0.19, 0.24
                lines = textwrap.wrap(text, 92, subsequent_indent="  ")
            else:
                size, weight, step, indent = 9.6, "normal", 0.19, 0.0
                lines = textwrap.wrap(text, 96)
            if kind == "h1":
                y -= 0.12
            for i, line in enumerate(lines):
                need = step * 1.25 + (0.1 if kind in ("h1", "h2", "h3") else 0.0)
                if y - need < bottom:
                    new_page()
                fig.text((0.72 + indent) / width, y / height, line, fontsize=size, fontweight=weight, va="top", ha="left")
                y -= step
            if kind in ("h1", "h2", "h3"):
                y -= 0.06
            else:
                y -= 0.055
            if kind == "h1":
                y -= 0.08
        fig.text(0.62, 0.35, f"TabPFN-3.5 loss-reserving hand-off brief  ·  {page_no}", fontsize=7.5, color="0.35")
        pdf.savefig(fig)
        plt.close(fig)
    print(f"wrote {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
