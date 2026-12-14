#!/bin/bash
# Builds the condensed (conference/chapter-length) manuscript in the conference template.
#   bash paper/short/build.sh  -> paper/short/Momani_GNN_leak_detection_short.docx (and .pdf if LibreOffice is installed)
# Requires pandoc. Figures are the same files as the full manuscript (../figures).
set -e
cd "$(dirname "$0")"
rm -rf _build && mkdir -p _build/fig _build/src && cp ../figures/*.png _build/fig/
cp src/paper.md _build/src/paper.md
( cd _build/src && pandoc paper.md -f markdown+pipe_tables+footnotes+tex_math_dollars+implicit_figures+fenced_divs \
    -t docx --reference-doc=../../../template/reference.docx -o ../../Momani_GNN_leak_detection_short.docx )
command -v soffice >/dev/null && soffice --headless --convert-to pdf Momani_GNN_leak_detection_short.docx >/dev/null 2>&1 || true
echo built
