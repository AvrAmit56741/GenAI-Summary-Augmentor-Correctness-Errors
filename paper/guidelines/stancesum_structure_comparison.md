# StanceSum vs. MorphEvalHeb: structure comparison (#P041)

*Written 2026-12-08. Reference: the StanceSum ARR submission the advisor sent (`~/Downloads/7786_StanceSum_An_Initial_Benc.pdf`, 19 pages). It is unpublished and was not accepted, so use it for structure only (#P041). Page numbers for our paper come from compiling `acl_latex.tex` on 2026-12-08.*

## Page budget

| Part | StanceSum page | Ours page |
|---|---|---|
| Abstract | 1 (about 190 words) | 1 (201 words) |
| Figure 1 | **top of p1**: a concrete example, article → summary A (stance kept) / B (stance shifted) | p5 (Table 1 is on p3) |
| 1 Introduction | p1–2 (about 1.3 pages), ends with **4 contribution bullets** | p1–3 (about 2 pages), **no contribution list** |
| 2 Related work | p2–3, 2 subsections, each ends with "how we differ" | p3–4 |
| 3 Benchmark (task, data, annotation, IAA, reference score) | p3–5 | §3 Taxonomy p4–5, §4 Augmentation p5–7 |
| 4 Method: overview of 5 steps + pipeline Fig. 3, then one subsection per step | p5–7 | §5 MorphEvalHeb p7 (short) |
| 5 Experiments: RQ1–RQ4, baselines, metrics, results | p7–8 | §6 Setup p7–10 (baselines alone: **p8–10**), §7 Results p10–13 |
| Conclusion | p8, 2 short paragraphs | p13 |
| Limitations | p9 | p13–14 |
| Appendix | A–I, p10–19 | A–F, p17–24 |
| **Body length** | **8 pages** | **13 pages** |
| Floats in body | 3 figures + 2 tables | 8 figures + 2 tables |

## What StanceSum does that we should copy

1. **The abstract order is the paper's order (#P038).** The abstract goes problem → observed failure → benchmark + framework → Hebrew vs. English result → takeaway. The intro paragraphs follow the same order, and so do §3 (benchmark), §4 (method) and §5 (results).
2. **Figure 1 sits at the top of page 1 and shows the whole idea (#P040).** One article, one good summary, one bad summary.
3. **The intro ends with explicit contribution bullets (#P004).** We have none.
4. **The method opens with a numbered overview**, "The method consists of five steps. First… Finally…", tied to one pipeline figure. Each step then gets a short subsection.
5. **Results are organized by research question.** RQ1–RQ4 are stated once in §5, and each results paragraph opens with a bold "RQ2: …" head.
6. **Baselines are short.** Four baseline groups fit in about 0.6 page, one paragraph each, with details sent to the appendix. Ours take 2+ pages (§6.2, p8–10).
7. **The appendix takes everything secondary**, with about 10 pointers from the body: the annotation guideline, prompts, classifier training, normalized-lexical baselines, all ablations (App. I), and the stance-shift counts.
8. **The conclusion is about 0.2 page** and the limitations about 0.3 page.

## What not to copy

The advisor said it has weaknesses. These are my guesses at likely reasons; the reviews are not available.
- It is small: 50 document-summary pairs, and English was machine-translated from the Hebrew.
- Its headline correlations are weak (Hebrew ρ = 0.30), with p-values but no confidence intervals.
- It relies on heuristic thresholds (topic Jaccard ≥ 0.5, etc.).
- It adds a displayed formula for standard cosine similarity (against #P037).

We already do better on scale (4,024 pairs) and on statistics (bootstrap CIs).

## Concrete actions for our paper (to reach 8 pages)

1. Move the workflow figure to Figure 1, at the top of page 1, and crop its frame (#P040).
2. Rewrite the intro in the order of the advisor's edited abstract, and end it with contribution bullets that point to sections.
3. Merge §3 Taxonomy and §4 Augmentation into one "Data" section, as StanceSum's §3 does. Keep one taxonomy table and the pipeline figure. Move Fig. 2 (LLM error analysis) or Fig. 3 to the appendix.
4. Cut §6.2 Baselines to about 0.5 page: one line per metric family, with the details in the appendix.
5. Results: either lead with RQs or keep the current subsections. Move §7.4 Analysis figures (Figs. 7–8) to the appendix.
6. **Fix a float bug:** `tab:main_results` (Table 2) floats to **page 22**, inside the appendix, although the body references it on p10. Also, the label `sec:Introduction` is attached to the end of Table 1 (line 173) and duplicates `sec:intro`.
7. Abstract check: it says the taxonomy was "derived from real LLM outputs". That conflicts with the new linguist-first §3. Align it with the advisor's edited abstract.
