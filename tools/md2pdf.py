"""Convert a Markdown file with headings, paragraphs, lists, tables and code blocks to PDF via LuaLaTeX.

    python tools/md2pdf.py TONG_HOP_KET_QUA.md            # -> TONG_HOP_KET_QUA.pdf next to the input

No pandoc needed (only the Python standard library and lualatex with Noto Sans). Supports: # headings, paragraphs,
- / 1. lists (nested by 2-space indent), | tables |, ``` code fences, **bold**, *italic*, `code`, [text](url).
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage{fontspec}
\setmainfont{Noto Sans}[Scale=0.93]
\setmonofont{DejaVu Sans Mono}[Scale=0.78]
\setsansfont{Noto Sans}[Scale=0.93]
\usepackage[a4paper,margin=1.8cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs,longtable,array}
\usepackage{fvextra}
\usepackage[table]{xcolor}
\usepackage[hidelinks]{hyperref}
\definecolor{ink}{HTML}{1F2937}
\definecolor{accent}{HTML}{4F46E5}
\color{ink}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.45em}
\setlength{\emergencystretch}{3em}
\renewcommand{\arraystretch}{1.15}
\usepackage{enumitem}
\setlist{itemsep=0.12em,topsep=0.2em,parsep=0.1em}
\usepackage{titlesec}
\titleformat{\section}{\large\bfseries\color{accent}}{}{0pt}{}
\titleformat{\subsection}{\normalsize\bfseries\color{accent}}{}{0pt}{}
\titleformat{\subsubsection}{\normalsize\bfseries}{}{0pt}{}
\newcommand{\cell}[1]{\raggedright\arraybackslash #1}
\begin{document}
"""

UNICODE = {"≥": r"$\ge$", "≤": r"$\le$", "→": r"$\to$", "←": r"$\leftarrow$", "×": r"$\times$", "−": "-",
           "Σ": r"$\Sigma$", "α": r"$\alpha$", "β": r"$\beta$", "≈": r"$\approx$", "★": r"$\star$", "Δ": r"$\Delta$",
           "−": "-", "–": "--", "—": "---", "\u202f": " ", "\u00a0": "~"}
SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def esc(text: str, code: bool = False) -> str:
    out = []
    for ch in text:
        if ch in SPECIAL:
            out.append(SPECIAL[ch])
        elif ch in UNICODE:
            out.append(UNICODE[ch])
        else:
            out.append(ch)
        if code and ch in "/._-:":
            out.append(r"\allowbreak{}")
    return "".join(out)


def inline(text: str) -> str:
    """Markdown inline markup -> LaTeX. Code spans are split off first so their content is not reinterpreted."""
    parts = re.split(r"(`[^`]+`)", text)
    res = []
    for p in parts:
        if p.startswith("`") and p.endswith("`") and len(p) > 2:
            res.append(r"\texttt{" + esc(p[1:-1], code=True) + "}")
            continue
        p = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: "\x00L" + m.group(1) + "\x01" + m.group(2) + "\x02", p)
        p = re.sub(r"\*\*([^*]+)\*\*", lambda m: "\x00B" + m.group(1) + "\x02", p)
        p = re.sub(r"(?<![\w*])\*([^*\s][^*]*?)\*(?![\w*])", lambda m: "\x00I" + m.group(1) + "\x02", p)
        p = esc(p)
        # markers survive esc(); turn them into commands (non-nested use is all the source needs)
        p = re.sub(r"\x00B(.*?)\x02", r"\\textbf{\1}", p)
        p = re.sub(r"\x00I(.*?)\x02", r"\\emph{\1}", p)
        p = re.sub(r"\x00L(.*?)\x01(.*?)\x02", r"\\href{\2}{\1}", p)
        res.append(p)
    return "".join(res)


def split_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    cells = re.split(r"(?<!\\)\|", line)
    return [c.strip().replace("\\|", "|") for c in cells]


def table(rows: list[list[str]]) -> str:
    head, body = rows[0], rows[2:]
    n = len(head)
    plain = lambda s: re.sub(r"[`*]", "", s)
    lens = [max([len(plain(r[i])) if i < len(r) else 0 for r in [head] + body] + [3]) for i in range(n)]
    weights = [min(max(l, 6), 60) ** 0.8 for l in lens]
    avail = 0.985  # fraction of \textwidth for the p-columns (the rest is column padding)
    widths = [avail * w / sum(weights) for w in weights]
    size = r"\scriptsize" if n >= 5 else r"\footnotesize" if n == 4 else r"\small"
    spec = "".join(r">{\cell}p{%.3f\textwidth}" % (w - 0.012) for w in widths)
    out = [r"{" + size, r"\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{@{}" + spec + "@{}}", r"\toprule"]
    out.append(" & ".join(r"\textbf{" + inline(c) + "}" for c in head) + r" \\ \midrule \endhead")
    out.append(r"\bottomrule \endlastfoot")
    for r in body:
        r = r + [""] * (n - len(r))
        out.append(" & ".join(inline(c) for c in r[:n]) + r" \\")
    out.append(r"\end{longtable}}")
    return "\n".join(out)


def convert(md: str) -> str:
    lines = md.splitlines()
    out = [PREAMBLE]
    i, para = 0, []
    stack: list[tuple[str, int]] = []  # (env, indent)

    def flush():
        nonlocal para
        if para:
            out.append(inline(" ".join(para)) + "\n")
            para = []

    def close_lists(to_indent: int = -1):
        while stack and stack[-1][1] > to_indent:
            out.append(r"\end{%s}" % stack.pop()[0])

    while i < len(lines):
        ln = lines[i]
        if ln.strip().startswith("```"):
            flush(); close_lists()
            i += 1
            code = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i]); i += 1
            out.append(r"\begin{Verbatim}[fontfamily=none,formatcom=\sffamily,fontsize=\scriptsize,breaklines=true,breakanywhere=true,frame=single,rulecolor=\color{black!25}]")
            out.extend(code)
            out.append(r"\end{Verbatim}")
            i += 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", ln)
        if m:
            flush(); close_lists()
            lvl = len(m.group(1))
            cmd = {1: "section*", 2: "section*", 3: "subsection*", 4: "subsubsection*"}[lvl]
            if lvl == 1:
                out.append(r"{\LARGE\bfseries\color{accent} " + inline(m.group(2)) + r"\par}\vspace{0.3em}")
            else:
                out.append(r"\%s{%s}" % (cmd, inline(m.group(2))))
            i += 1
            continue
        if ln.strip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|?\s*:?-{2,}", lines[i + 1]):
            flush(); close_lists()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i])); i += 1
            out.append(table(rows))
            continue
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", ln)
        if m:
            flush()
            indent = len(m.group(1))
            env = "enumerate" if m.group(2)[0].isdigit() else "itemize"
            close_lists(indent)
            if not stack or stack[-1][1] < indent:
                out.append(r"\begin{%s}" % env)
                stack.append((env, indent))
            out.append(r"\item " + inline(m.group(3)))
            i += 1
            # continuation lines of the item
            while i < len(lines) and lines[i].strip() and re.match(r"^\s+\S", lines[i]) and not re.match(r"^\s*([-*]|\d+\.)\s", lines[i]):
                out[-1] += " " + inline(lines[i].strip()); i += 1
            continue
        if not ln.strip():
            flush()
            close_lists()
            i += 1
            continue
        if stack:
            close_lists()
        para.append(ln.strip())
        i += 1
    flush(); close_lists()
    out.append(r"\end{document}")
    return "\n".join(out)


def main() -> None:
    src = Path(sys.argv[1]).resolve()
    tex = convert(src.read_text())
    with tempfile.TemporaryDirectory() as d:
        t = Path(d) / (src.stem + ".tex")
        t.write_text(tex)
        for _ in range(2):  # twice: longtable column widths settle
            r = subprocess.run(["lualatex", "-interaction=nonstopmode", "-halt-on-error", t.name], cwd=d,
                               capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-3000:])
            sys.exit("lualatex failed")
        missing = sorted(set(re.findall(r"Missing character: There is no (.) \(U\+([0-9A-F]+)\)", r.stdout)))
        if missing:
            print("glyphs missing from the font:", missing)
        (src.parent / (src.stem + ".pdf")).write_bytes((Path(d) / (src.stem + ".pdf")).read_bytes())
    print("wrote", src.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
