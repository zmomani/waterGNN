# Word-count statistics — condensed manuscript

File: paper/short/Momani_GNN_leak_detection_short.docx (built from paper/short/src/paper.md)  
Counting rule: every word in the document body as Word counts it (text, captions, table cells, references, biographies); equations and author footnotes excluded. Limit in the template: 6,000–8,000 words including references.

## Totals

| Part | Words |
|---|---:|
| Title, authors, abstract (298), keywords | 339 |
| Body text, Sections 1–7 | 7099 |
| Figure and table captions (6 figures, 3 tables) | 389 |
| Table cell contents | 290 |
| References (23 entries) | 688 |
| Author biographies: written (106) + placeholders (74) | 180 |
| **Total as built** | **8985** |
| Over the 8,000 limit | 985 |
| Author-affiliation footnotes (normally not counted) | 106 |
| Pages | 19 |

## Projection with the remaining biographies

Biographies written: Momani (66 words), Alqadi (40 words). Placeholders remaining: 4 (Daraosheh, Motlaq, Abul-Futouh, Weigand), currently 74 words.  
Assuming 60 words each, in the style of the two written ones:

| Scenario | Total |
|---|---:|
| As built (placeholders in place) | 8985 |
| With four biographies at 60 words each | 9151 |
| With four biographies at 100 words each | 9311 |
| Words to cut to reach 8,000 (60-word bios) | 1151 |

## By section

| Section | Words |
|---|---:|
| 1. Introduction | 657 |
| 2. Background and Related Work | 0 |
| 2.1 Intermittent water supply in Jordan | 220 |
| 2.2 Leak detection with and without graph neural networks | 289 |
| 2.3 The gap | 194 |
| 3. Dataset Creation | 94 |
| 3.1 Source network and sectorisation | 265 |
| 3.2 Supply schedule, household storage and delivery | 229 |
| 3.3 Leaks, simulation and released runs | 288 |
| 3.4 Behaviour of the generated data | 340 |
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
| 6.3 Reference: continuous supply (E1) | 138 |
| 6.4 The cost of intermittency (E2, E3) | 445 |
| 6.5 Robustness when conditions change (E4, E5) | 410 |
| 6.6 Classification of anomalies | 303 |
| 6.7 Discussion | 558 |
| 7. Conclusions | 305 |

## Against the full manuscript (v34)

| | Full v34 | Condensed | Kept |
|---|---:|---:|---:|
| Words | 17,631 | 8,985 | 51% |
| Figures | 16 | 6 | 6/16 |
| Tables | 9 | 3 | 3/9 |
| References | 36 | 23 | 23/36 |
| Pages (template) | 37 | 19 | |

Figures kept (new numbering): 1 sector map (v34 Fig. 1); 2 one-week signals (Fig. 3); 3 detection pipeline (Fig. 8); 4 experimental design (Fig. 9); 5 two-residual comparison (Fig. 12); 6 robustness error (Fig. 16).  
Figures moved to the supplement: v34 Figs. 2, 4, 5, 6, 7, 10, 11, 13, 14, 15.  
Tables kept: 1 regime parameters (v34 Table 2); 2 E1 results (Table 6); 3 all intermittent-supply results (Tables 7 and 8 merged).  
Tables moved to the supplement: v34 Tables 1, 3, 4, 5, 9.  
References dropped (cited only for one clause in v34): Wan 2022; Romero-Ben 2022 and 2023; Romano 2014; Kang 2018; Fan 2021; Soldevila 2019; Zhou 2019; Ilaya-Ayza 2017; Kurian 2023; Khaled 2026; van Gemert 2026; Vittori 2025; Galaitsi 2016.

## Options to reach 8,000 (approximate savings)

1. Drop Figure 2 and the p673 burst paragraph in §3.4 — about 250 words; loses the illustration of why intermittency is hard.
2. Cut §6.6 classification to one paragraph — about 180; loses the feature-level explanation of the abrupt/gradual collapse.
3. Drop the supply-aware variant and localisation-test sentences — about 90; minor results.
4. Drop Table 2 (E1), keep the text — about 125; loses delay/distance medians.
5. Drop the four tool citations (Rossman, Wagner, Page, Kyriakou) — about 120.
6. Keep all four remaining biographies to 40 words — about 80 against the 60-word projection.
