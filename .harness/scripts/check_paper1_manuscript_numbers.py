"""Check that every decimal number in the Paper 1 manuscript exists in a source document.

The manuscript (papers/preserve_vs_reify/preserve_vs_reify.tex) introduces no new measurement; every
figure is carried over from a results document generated from the run artifacts. This script
extracts each decimal number from the manuscript body (comments stripped) and fails if one does not
appear verbatim in any source document, so a typo or a stale number cannot slip into the paper.

    uv run --frozen python .harness/scripts/check_paper1_manuscript_numbers.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEX = ROOT / "papers" / "preserve_vs_reify" / "preserve_vs_reify.tex"
# Since revision 4 (2026-11-27) every run result comes from the RTX 5070 rerun, through one generated document.
# The 3060 Ti results documents are left out. Some first-run values still sit in the documents below (the related-work
# comparison and the charters quote them), so stale values are caught by the superseded list, not by their absence.
SOURCES = [
    ROOT / "docs" / "paper1-rtx5070-results.md",
    ROOT / "docs" / "related-work-hkg-comparison.md",
    ROOT / "docs" / "charter-stare-input-representation-v1.md",
    ROOT / "docs" / "charter-stare-native-encoder-v1.md",
    ROOT / "docs" / "charter-hahe-same-harness-v1.md",
]
# Not measurements: software versions (2.10, 2.6.1), the minimum sign-flip p 2/32 (0.0625), label smoothing (0.1).
# Derived in the text from source numbers (the rest are listed in docs/paper1-rtx5070-results.md):
#   0.13   = 0.478 - 0.348 (GLoRE pair vs node aggregation, related-work comparison)
#   1.6 = (5,068,016 - 4,989,016) / 4,989,016 in %;  4.9 = (5,318,216 - 5,068,016) / 5,068,016 in %
ALLOWED = {"2.10", "2.6.1", "0.0625", "0.1", "0.13", "1.6", "4.9"}
# Not followed by a word character or by ".<digit>" (a version such as 2.6.1). Before 2026-11-27 any following "."
# excluded the match, so a number that ends a sentence ("... is 0.6766.") was never checked.
NUMBER = re.compile(r"(?<![\w.])[+-]?\d+\.\d+(?!\w|\.\d)")
GRAPHICS_OPTIONS = re.compile(r"\\includegraphics\[[^\]]*\]")
# A LaTeX comment starts at an unescaped %. Splitting at every % (the check before 2026-11-27) also dropped the rest
# of any line after "95\%" or "14\%", so those numbers were never checked.
COMMENT = re.compile(r"(?<!\\)%.*$")
# The last section of the results document lists first-run (3060 Ti) values; none may appear in the manuscript, even
# though older documents among SOURCES still contain them.
RESULTS_DOC = ROOT / "docs" / "paper1-rtx5070-results.md"
STALE_HEADING = "## Superseded first-run values"


def body(tex: str) -> str:
    lines = ["" if line.lstrip().startswith("%") else COMMENT.sub("", line) for line in tex.splitlines()]
    text = "\n".join(lines)
    return GRAPHICS_OPTIONS.sub("", text[text.index("\\begin{document}"):])


def main() -> int:
    tex = body(TEX.read_text(encoding="utf-8"))
    texts = []
    stale: set[str] = set()
    for path in SOURCES:
        text = path.read_text(encoding="utf-8")
        if path == RESULTS_DOC:
            text, heading, block = text.partition(STALE_HEADING)
            if not heading:
                print(f"{RESULTS_DOC.name} has no '{STALE_HEADING}' section; regenerate it")
                return 1
            stale = {n.lstrip("+-") for n in NUMBER.findall(block)}
        texts.append(text)
    corpus_numbers = {n.lstrip("+-") for n in NUMBER.findall("\n".join(texts))}
    missing = []
    found = 0
    tex_numbers = sorted({n.lstrip("+-") for n in NUMBER.findall(tex)})
    for raw in tex_numbers:
        if raw in ALLOWED:
            continue
        if raw in corpus_numbers:
            found += 1
        else:
            missing.append(raw)
    stale_hits = [raw for raw in tex_numbers if raw in stale]
    print(f"checked {found + len(missing)} distinct decimal numbers in {TEX.name}; {found} found in the sources")
    if missing:
        print("NOT FOUND in any source document:", ", ".join(missing))
    if stale_hits:
        print("FIRST-RUN values still in the manuscript:", ", ".join(stale_hits))
    if missing or stale_hits:
        return 1
    print("every decimal number in the manuscript appears in a source document, and none is a superseded value")
    return 0


if __name__ == "__main__":
    sys.exit(main())
