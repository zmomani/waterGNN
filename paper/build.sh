#!/bin/bash
# Builds the manuscript in the conference template.
#   bash paper/build.sh            -> paper/Momani_GNN_leak_detection.docx (and .pdf if LibreOffice is installed)
# Requires pandoc; the figures in paper/figures are referenced from the source as ../fig/figNN.png.
set -e
cd "$(dirname "$0")"
rm -rf _build && mkdir -p _build/fig && cp figures/*.png _build/fig/
mkdir -p _build/src && { cat src/p1.md; echo; cat src/p2.md; echo; cat src/p3.md; echo; cat src/p4.md; echo; cat src/p5.md; } > _build/src/paper.md
( cd _build/src && pandoc paper.md -f markdown+pipe_tables+footnotes+tex_math_dollars+implicit_figures+fenced_divs \
    -t docx --reference-doc=../../template/reference.docx -o ../../Momani_GNN_leak_detection.docx )
command -v soffice >/dev/null && soffice --headless --convert-to pdf Momani_GNN_leak_detection.docx >/dev/null 2>&1 || true
echo built
