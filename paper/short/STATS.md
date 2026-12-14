# Word-count statistics — condensed manuscript

File: paper/short/Momani_GNN_leak_detection_short.docx (built from paper/short/src/paper.md). Counting rule: every word in the document body as Word counts it (text, captions, table cells, references, biographies); equations and author footnotes excluded. Template limit: 6,000–8,000 words including references.

## Totals

| Part | Words |
|---|---:|
| Title, authors, abstract (298), keywords | 339 |
| Body text, Sections 1–7 | 6902 |
| Figure and table captions (5 figures, 2 tables) | 337 |
| Table cell contents | 222 |
| References (19 entries) | 556 |
| Author biographies: written (87) + placeholders (86) | 173 |
| **Total as built** | **8529** |
| Projected with the four remaining biographies at 40 words each | 8603 |
| Over the 8,000 limit (projected) | 603 |
| Pages | 18 |

## By section

| Section | Words |
|---|---:|
| 1. Introduction | 657 |
| 2. Background and Related Work | 0 |
| 2.1 Intermittent water supply in Jordan | 210 |
| 2.2 Leak detection with and without graph neural networks | 259 |
| 2.3 The gap | 194 |
| 3. Dataset Creation | 94 |
| 3.1 Source network and sectorisation | 265 |
| 3.2 Supply schedule, household storage and delivery | 225 |
| 3.3 Leaks, simulation and released runs | 288 |
| 3.4 Behaviour of the generated data | 290 |
| 3.5 What the comparison isolates, and what it does not | 214 |
| 4. Method | 66 |
| 4.1 Graph and features | 149 |
| 4.2 Reconstruction model | 607 |
| 4.3 Detection and localisation | 264 |
| 4.4 Classification of anomalies | 118 |
| 4.5 Baselines without graph structure | 133 |
| 5. Experimental Design | 483 |
| 6. Results and Discussion | 78 |
| 6.1 The model of normal pressure | 264 |
| 6.2 Choice of residual | 249 |
| 6.3 Reference: continuous supply (E1) | 135 |
| 6.4 The cost of intermittency (E2, E3) | 392 |
| 6.5 Robustness when conditions change (E4, E5) | 360 |
| 6.6 Classification of anomalies | 254 |
| 6.7 Discussion | 558 |
| 7. Conclusions | 305 |

## Against the full manuscript (v34)

| | Full v34 | Condensed |
|---|---:|---:|
| Words | 17,631 | 8,529 |
| Figures | 16 | 5 |
| Tables | 9 | 2 |
| References | 36 | 19 |
| Pages | 37 | 18 |

Figures kept (new numbering): 1 sector map (v34 Fig. 1); 2 detection pipeline (Fig. 8); 3 experimental design (Fig. 9); 4 two-residual comparison (Fig. 12); 5 robustness error (Fig. 16). All other v34 figures are in the supplement.  
Tables kept: 1 regime parameters (v34 Table 2); 2 all intermittent-supply results (v34 Tables 7 and 8 merged). The E1 table (v34 Table 6) is in the supplement; its headline numbers are in §6.3.  
References dropped from v34 (17): Wan 2022; Romero-Ben 2022, 2023; Romano 2014; Kang 2018; Fan 2021; Soldevila 2019; Zhou 2019; Ilaya-Ayza 2017; Kurian 2023; Khaled 2026; van Gemert 2026; Vittori 2025; Galaitsi 2016; Bivins 2017; Zanfei 2022; Truong 2024; Rossman 2020.

## Cuts applied beyond the first condensation

- Table E1 removed, headline figures kept in the text.
- One-week signal figure removed; burst-signature paragraph compressed.
- §6.6 classification reduced to one paragraph (confusion matrices in the supplement).
- Supply-aware variant and threshold-independent localisation test removed (both in the supplement).
- EPANET manual citation removed (Wagner 1988 and EPyT remain).
- Remaining biographies capped at 40 words.

## Remaining options

- Discussion §6.7 to its first paragraph plus Limitations: about 250 words.
- Conclusions to one paragraph: about 120.
- §4.2 ChebConv paragraph to the equation and one sentence: about 120.
- §5 metrics paragraph to the formula and one sentence: about 100.
