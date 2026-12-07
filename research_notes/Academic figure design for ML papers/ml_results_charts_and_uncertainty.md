# Visualizing ML/NLP Experimental Results: Uncertainty, Statistical Evidence, and Chart Choice

Note on verification. Items marked **[fetched]** were checked against the primary page or the repo README in this session. Items marked **[known; not re-fetched]** come from the primary paper's well-known abstract or contribution, with its canonical URL. Before quoting exact numbers from the second group in the thesis, check them against the PDF.

---

## (A1) Error bars: SD vs SE vs 95% CI, reading overlap, captions, asymmetric/bootstrap intervals

### Takeaway
SD bars describe spread. SE and CI bars describe uncertainty in an estimate. How much overlap means "significant" depends entirely on which bar type is drawn. So every caption must name the bar type, the n, and what n counts (seeds, test items, bootstrap resamples). For bounded or skewed ML metrics (AUC, balanced accuracy, Kendall tau, ECE), percentile or BCa bootstrap CIs, drawn asymmetrically, are the honest default.

### Cited Findings
- Krzywinski & Altman, "Error bars", *Nature Methods* 10:921–922 (2013). Treating non-overlapping s.e.m. bars as a significant difference is wrong. With n = 10, s.e.m. bars that just touch correspond to P ≈ 0.17, and P = 0.05 needs a gap of about 1 s.e.m. between the bars. 95% CI bars can overlap by up to ~50% and still indicate P < 0.05 **[fetched via search summary]**. Sources: [Nature Methods](https://www.nature.com/articles/nmeth.2659); [PSU Pure record](https://pure.psu.edu/en/publications/points-of-significance-error-bars/).
- Cumming & Finch (2005), "Inference by eye", *American Psychologist* 60(2):170–180. These rules assume two independent groups with 95% CIs and n ≥ ~10 per group. Arms overlapping by about half an average margin of error means p ≈ .05. Intervals that just touch mean p ≈ .01. The rules do not apply to paired or repeated-measures designs, where you need a CI on the difference instead **[secondary summaries via search]**. Sources: [Cumming & Finch summary (Utah library)](https://sci.utah.edu/~kpotter/Library/Papers/cumming:2005:CIRP/index.html); [Cumming 2009, Stat Med, "Inference by eye: reading the overlap of independent CIs"](https://eclass-b.uoa.gr/modules/document/file.php/ECD405/%CE%A0%CE%BF%CF%83%CE%BF%CF%84%CE%B9%CE%BA%CE%AE%20%CE%9C%CE%B5%CE%B8%CE%BF%CE%B4%CE%BF%CE%BB%CE%BF%CE%B3%CE%AF%CE%B1%20-%20%CE%A3%CF%84%CE%B1%CF%84%CE%B9%CF%83%CF%84%CE%B9%CE%BA%CE%AE/%CE%92%CE%B9%CE%B2%CE%BB%CE%B9%CE%BF%CE%B3%CF%81%CE%B1%CF%86%CE%AF%CE%B1/Statistics%20in%20Medicine%20-%202008%20-%20Cumming%20-%20Inference%20by%20eye%20Reading%20the%20overlap%20of%20independent%20confidence%20intervals.pdf); [CBU statistics wiki FAQ on CIs](https://imaging.mrc-cbu.cam.ac.uk/statswiki/FAQ/cis).
- Two 95% CIs can overlap while the difference is still significant. Only non-overlap of 95% CIs implies significance. [CBU stats wiki](https://imaging.mrc-cbu.cam.ac.uk/statswiki/FAQ/cis).
- GraphPad's rule of thumb holds only for roughly equal n: overlapping SEM bars mean P > 0.05, and non-overlapping SEM bars allow no conclusion. With SD bars, no conclusion is possible either way. GraphPad also shows a counterexample where SEM bars overlap with very unequal n but P = 0.005. [GraphPad Prism guide](https://graphpad.com/guides/prism/latest/statistics/stat_relationship_between_significa.htm).
- Bar-type reporting in practice: among physiology papers that used bar graphs, 77.6% showed mean ± SE and 15.3% mean ± SD **[fetched]**. [Weissgerber et al. 2015, PLOS Biol](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.1002128).

### Inferences
- For this thesis: run the paired bootstrap over test items (one AUC/balanced-accuracy value per resample, B ≥ 1,000, ideally 10,000). Report percentile or BCa 95% CIs. Draw them asymmetrically with `ax.errorbar(x, y, yerr=[[y-lo],[hi-y]])`. AUC near 1.0 and Kendall tau near ±1 have skewed sampling distributions, so symmetric ±1.96·SE bars can run past the metric's range.
- Two models scored on the same test set are paired. Overlap rules for independent CIs are then conservative and misleading. Plot or report the CI of the **difference** (paired bootstrap of AUC_A − AUC_B), not two separate CIs.
- Suggested caption template: "Points: AUC on the N = … test pairs; bars: 95% percentile bootstrap CI (B = 10,000 resamples of test items); seeds: …". Always say what was resampled.

### Gaps
- The original Cumming & Finch 2005 full text was not fetched. The rule wording above comes from secondary summaries and Cumming's 2009 follow-up.
- No primary source was found that tests bootstrap-CI overlap rules specifically for AUC.

---

## (A2) ML/NLP statistics literature and the figures it recommends

### Takeaway
The NLP and ML statistics literature agrees on four points. Treat a model as a **distribution** over seeds and data splits, not a single number. Use paired tests (bootstrap or permutation) for test-set comparisons. Report interval estimates. Show distributions: seed strip or violin plots, empirical CDFs, performance profiles, expected-validation-performance curves, and probability-of-improvement plots.

### Cited Findings
- **Dror et al. 2018, "Hitchhiker's Guide to Testing Statistical Significance in NLP"** (ACL). Sets out a protocol for choosing a significance test based on the task, the metric, and whether normality can be assumed. Its survey of ACL/TACL 2017 papers found significance testing often ignored or misused. An arXiv appendix lists recommended tests per NLP task and metric **[fetched via search]**. [ACL Anthology P18-1128](https://aclanthology.org/P18-1128/); [appendix arXiv 1809.01448](https://arxiv.org/pdf/1809.01448).
- **Dror, Shlomov & Reichart 2019, "Deep Dominance"** (ACL). Comparing DNNs properly means comparing their **empirical score distributions** on unseen data, because training is non-convex and seed-dependent. It adapts an Almost Stochastic Dominance test **[fetched]**. [ACL Anthology P19-1266](https://aclanthology.org/P19-1266/). Epsilon guidance is **[known; not re-fetched]**: the paper uses ε_min and suggests ε < 0.5 as the dominance threshold. Check this in the [PDF](https://aclanthology.org/P19-1266.pdf). The natural figure is overlaid empirical CDFs of seed scores.
- **Ulmer, Hardmeier & Frellsen 2022, "deep-significance"**. A Python package implementing ASO, with recommendations such as ε_min < 0.2 as a stricter threshold and Bonferroni correction for multiple comparisons **[known; not re-fetched]**. [arXiv 2204.06815](https://arxiv.org/abs/2204.06815); [GitHub](https://github.com/Kaleidophon/deep-significance).
- **Agarwal et al. 2021, "Deep RL at the Edge of the Statistical Precipice"** (NeurIPS Outstanding Paper). Recommends interval estimates of aggregate performance, performance profiles, and robust aggregates such as IQM, because few-run point estimates ignore uncertainty **[fetched abstract]**. [arXiv 2108.13264](https://arxiv.org/abs/2108.13264).
  - The rliable README covers stratified bootstrap CIs (`rly.get_interval_estimates(score_dict, aggregate_func, reps=50000)`, plotted with `plot_utils.plot_interval_estimates`). It also covers IQM, which is "robust to outlier scores but more statistically efficient than median" (`metrics.aggregate_iqm`). Other tools listed there: the optimality gap; probability of improvement (`metrics.probability_of_improvement`, `plot_utils.plot_probability_of_improvement`); performance profiles (`rly.create_performance_profile`, `plot_utils.plot_performance_profiles`), which it recommends over per-task tables; and sample-efficiency curves with CI bands. The README says the mean is "often dominated by performance on outlier tasks" and the median is statistically inefficient **[fetched]**. [rliable GitHub](https://github.com/google-research/rliable).
- **Bouthillier et al. 2021, "Accounting for Variance in ML Benchmarks"** (MLSys). Data sampling, parameter initialisation, hyperparameter choice, and data augmentation all affect results markedly. Randomising more sources of variation brings an estimator closer to the ideal one, at 51× lower cost than the full ideal estimator **[fetched abstract]**. [arXiv 2103.03098](https://arxiv.org/abs/2103.03098). The paper's recommendation to report P(A > B) with a decision threshold (they discuss γ ≈ 0.75) and its suggested number of runs are **[known; not re-fetched]**. Verify in the PDF.
- **Dodge et al. 2019, "Show Your Work"** (EMNLP). Proposes **expected validation performance (EVP) curves**: the x-axis is the number of hyperparameter trials or the training time, and the y-axis is the expected maximum validation score at that budget. Several published comparisons flip depending on budget **[fetched abstract]**. [arXiv 1909.03004](https://arxiv.org/abs/1909.03004).
- **Reimers & Gurevych 2017, "Reporting Score Distributions Makes a Difference"** (EMNLP). For BiLSTM-CRF sequence taggers, changing only the random seed produces statistically significant differences. The authors recommend reporting score distributions (mean, SD, and plots) over many seeds instead of single runs **[known; not re-fetched]**. [ACL Anthology D17-1035](https://aclanthology.org/D17-1035/).
- **Berg-Kirkpatrick, Burkett & Klein 2012, "An Empirical Investigation of Statistical Significance in NLP"** (EMNLP). Describes the paired bootstrap over test items and studies how gains relate to significance across test sets **[known; not re-fetched]**. [ACL Anthology D12-1091](https://aclanthology.org/D12-1091/).
- **Card et al. 2020, "With Little Power Comes Great Responsibility"** (EMNLP). Many NLP test sets and comparisons are underpowered to detect typical reported improvements of about 1 point. The authors recommend power analysis before running experiments **[known; not re-fetched]**. [arXiv 2010.06595](https://arxiv.org/abs/2010.06595).

### Inferences
- Figures this literature implies for the thesis:
  1. **Seed or bootstrap distribution plot**: a strip or swarm plot of per-seed scores over a box or violin, with the median marked.
  2. **Forest plot of paired differences**: one row per comparison, showing Δ AUC with a 95% paired-bootstrap CI and a vertical line at 0.
  3. **Empirical CDF overlay** of seed scores for two systems, to visualise ASO.
  4. **Probability-of-improvement plot** (rliable style) when several detectors are compared.
  5. An **EVP curve** if hyperparameter searches differ between systems.
- The binary factual-consistency classifier is not multi-task RL. Performance profiles become useful when aggregating across many datasets or error types, as in a per-error-type breakdown. IQM matters only when aggregating across tasks or runs.

### Gaps
- The Bouthillier P(A > B) threshold, the Dror 2019 ε value, and Card et al.'s exact power numbers were not verified from full text in this session.

---

## (A3) Show raw data, not just bars (dynamite-plot criticism)

### Takeaway
With small n, such as 3–10 seeds, show every point. Bar ± error ("dynamite") plots hide the distribution, outliers, and pairing.

### Cited Findings
- Weissgerber et al. 2015 reviewed 703 physiology papers. 85.6% used bar graphs. Distribution-revealing plots were rare: scatterplots in 13.4%, histograms 8.0%, box plots 5.3%. The median smallest group had n = 4. "Summary statistics are only meaningful if there are enough data to summarize." Very different datasets can produce the same bar graph, and bar graphs can make paired data look independent. The authors recommend univariate scatterplots, and medians for nonparametric analyses **[fetched]**. [PLOS Biology](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.1002128).
- Krzywinski & Altman's companion column "Visualizing samples with box plots" (Nature Methods 2014) presents box plots as the distribution-aware alternative **[search listing only]**. [PDF copy](https://course.khoury.northeastern.edu/cs7280sp16/CS7280-Spring16_files/NatureMethods-boxplots.pdf).

### Inferences
- In matplotlib, draw `ax.scatter` with small horizontal jitter on top of `ax.boxplot` or `ax.violinplot`. Do not draw violins for n < ~10, because the KDE is unreliable; with that few points, show the points plus the median or mean and the CI. For paired designs (same seed or test set across models), connect each pair with a thin line, as in a slope chart.

### Gaps
- None material.

---

## (A4) Uncertainty visualization research (Padilla, Kay, Hullman)

### Takeaway
Readers routinely misread intervals. Frequency-framed displays, such as quantile dotplots and hypothetical outcome plots, improve probabilistic judgments. Authors often leave uncertainty out for rhetorical reasons, which is exactly what thesis figures should avoid.

### Cited Findings
- Hullman 2019, "Why Authors Don't Visualize Uncertainty" (IEEE TVCG / InfoVis), surveyed 90 visualization authors and interviewed 13 influential designers. She found "a clear contradiction" between authors acknowledging that uncertainty is valuable and the norm of omitting it. She explains this with a rhetorical model in which authors edit data to guide audiences **[fetched via search]**. [arXiv 1908.01697](https://arxiv.org/abs/1908.01697v1); [project page](https://mucollective.northwestern.edu/project/2019-value-of-uncertainty-vis).
- Kay et al. 2016, "When (ish) is My Bus?" (CHI), introduced **quantile dotplots**: a distribution drawn as, for example, 20 or 50 dots, each an equal-probability quantile. These improved probability estimates compared with density plots **[known; not re-fetched]**. [ACM DL / author PDF](https://mucollective.northwestern.edu/files/2016-WhenIsMyBus-CHI.pdf).
- Hullman, Resnick & Adar 2015, "Hypothetical Outcome Plots Outperform Error Bars and Violin Plots…" (PLOS ONE). Animated draws from the distribution beat error bars and violins for some inference tasks **[known; not re-fetched]**. [PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0142444).
- Padilla, Kay & Hullman 2022, "Uncertainty Visualization" (Wiley StatsRef / Computational Statistics in Data Science). A review chapter covering interval plots, densities, frequency framing, and the cognitive biases involved, including deterministic construal of error bars **[known; not re-fetched]**. [PsyArXiv preprint](https://psyarxiv.com/ebd6r/).

### Inferences
- HOPs don't work in a printed thesis. Gradient or "half-eye" intervals, CI bars over raw points, and quantile dotplots of bootstrap distributions are the printable options. For a single headline claim such as "model A beats B", a small histogram or quantile dotplot of the bootstrap Δ AUC distribution with 0 marked communicates the result directly.

### Gaps
- The Kay 2016 and Padilla 2022 URLs were not re-fetched. Confirm their links.

---

## (B1) Model comparison, ablations, scaling, learning and training curves

### Takeaway
A table gives exact numbers. A dot plot or forest plot with CIs shows whether the differences are real. Use log axes for scaling, show seed bands on learning curves, and disclose any smoothing.

### Cited Findings
- rliable recommends plotting interval estimates as horizontal CI bars per method per metric, and performance profiles instead of large per-task tables **[fetched]**. [rliable](https://github.com/google-research/rliable).
- rliable's sample-efficiency curves plot IQM with stratified-bootstrap CI bands against the training budget **[fetched]**. [rliable](https://github.com/google-research/rliable).
- EVP curves (Dodge et al.) plot performance against compute budget so that comparisons do not depend on the tuning budget **[fetched]**. [arXiv 1909.03004](https://arxiv.org/abs/1909.03004).

### Inferences (practitioner guidance; no single primary source found)
- **Model comparison**: use a horizontal dot plot sorted by the point estimate, with 95% bootstrap CI whiskers, a vertical reference line for the baseline (or majority-class / 0.5 AUC), and exact values in a companion table. Keep the axis tight but declared; dot plots don't need a zero baseline, but bar charts do.
- **Ablations**: plot Δ from the full model (a forest plot with paired CIs), not absolute scores. That puts the effect on the axis directly.
- **Scaling curves**: use a log-x axis for parameters, data, or compute. If you fit a power law, plot it on log-log axes and state the fit range and functional form. Do not extrapolate outside the plotted range without a shaded caveat.
- **Training curves**: if you apply EMA or a moving average, show the raw curve faintly underneath and state the smoothing window in the caption. Smoothing shifts peaks and hides instability. Use mean ± band across seeds, naming whether the band is SD, SE, or CI.

### Gaps
- No primary peer-reviewed source on smoothing pitfalls in training curves was found in this session.

---

## (B2) Calibration and reliability diagrams

### Takeaway
A reliability diagram should be paired with a histogram of bin counts. Use equal-mass (adaptive) bins, or report sensitivity to bin choice. Add consistency or confidence bands. ECE should not be the only number reported, because it depends on binning and is biased.

### Cited Findings
- Guo et al. 2017, "On Calibration of Modern Neural Networks" (ICML). Popularised reliability diagrams paired with a confidence histogram, along with ECE and temperature scaling. It showed that modern deep networks are overconfident **[known; not re-fetched]**. [arXiv 1706.04599](https://arxiv.org/abs/1706.04599).
- Nixon et al. 2019, "Measuring Calibration in Deep Learning". ECE is "the most popular metric" but "has numerous flaws". Results depend on design choices such as the number of bins and whether only the max probability is used. The ranking of recalibration methods depends heavily on which calibration measure is chosen. Adaptive binning keeps rankings more stable as the bin count varies and is recommended. L2 is preferred over L1 **[fetched abstract]**. [arXiv 1904.01685](https://arxiv.org/abs/1904.01685).
- Kumar, Liang & Ma 2019, "Verified Uncertainty Calibration" (NeurIPS). Binned estimates **underestimate** calibration error for continuous-output models. The authors propose a scaling-binning calibrator and a debiased estimator **[known; not re-fetched]**. [arXiv 1909.10155](https://arxiv.org/abs/1909.10155).
- Bröcker & Smith 2007, "Increasing the Reliability of Reliability Diagrams" (Weather and Forecasting). Proposes **consistency bars**: the range within which observed frequencies would fall if the forecast were perfectly calibrated, obtained by resampling. They separate real miscalibration from sampling noise **[known; not re-fetched]**. [AMS journals](https://journals.ametsoc.org/view/journals/wefo/22/3/waf993_1.xml).
- scikit-learn's `CalibrationDisplay` / `calibration_curve` supports `strategy='uniform'` (equal-width) and `strategy='quantile'` (equal-mass) bins **[known; not re-fetched]**. [scikit-learn docs](https://scikit-learn.org/stable/modules/calibration.html).

### Inferences
- For a binary consistency classifier, plot P(positive) rather than "confidence = max prob", so both classes are covered. Use quantile bins (10–15). Put a bin-count histogram underneath on a shared x-axis, add the diagonal, and add bootstrap or consistency bands. Report ECE with a bootstrap CI and the bin settings, and consider also reporting the Brier score or a debiased ECE.

### Gaps
- Bröcker & Smith and Kumar et al. were not re-fetched, so exact procedural details are unverified.

---

## (B3) ROC vs precision–recall curves

### Takeaway
ROC curves are invariant to class balance and can look deceptively good on imbalanced data. PR curves show precision directly and have a baseline equal to the positive rate. With imbalance, show PR (or both), mark operating points, and never interpolate PR points linearly.

### Cited Findings
- Saito & Rehmsmeier 2015 (PLOS ONE). ROC curves "stay unchanged" when the class ratio changes, while PR curves shift and so reflect real practical performance. The PR random baseline is y = P/(P+N), about 0.09 at 1:10, whereas the ROC baseline is fixed. On imbalanced test set T2, PR showed that most miRNA tools were near random, which ROC hid. PR curves need non-linear interpolation, and linear interpolation misleads. Survey: of 58 SVM genome-wide studies, 60.3% used ROC and only 6.0% used PR. The authors "strongly recommend" PR for imbalanced data **[fetched]**. [PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432).
- Davis & Goadrich 2006, "The Relationship Between Precision-Recall and ROC Curves" (ICML). A curve dominates in ROC space if and only if it dominates in PR space. Linear interpolation in PR space is incorrect. Optimising AUC-ROC does not guarantee optimising AUC-PR **[known; not re-fetched]**. [Paper PDF](https://www.biostat.wisc.edu/~page/rocpr.pdf).
- scikit-learn's `PrecisionRecallDisplay` uses step-wise average precision rather than trapezoidal AUC-PR, for the interpolation reason above **[known; not re-fetched]**. [scikit-learn docs](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).

### Inferences
- In the thesis, plot ROC and PR side by side with square aspect ratios, using `ax.set_aspect('equal')` for ROC. Draw the chance line, which is the diagonal for ROC and a horizontal line at prevalence for PR. Mark the deployed threshold, for example the balanced-accuracy-optimal threshold chosen on validation, with a labelled marker on both curves. Add bootstrap CI bands, or several thin bootstrap curves. Report AP rather than trapezoidal AUC-PR.

### Gaps
- Whether the thesis test set is imbalanced determines how much PR matters; the data was not inspected here.

---

## (B4) Confusion matrices, heatmaps, correlation matrices

### Takeaway
Say which normalisation you used: by row (recall), by column (precision), or none (counts). Annotate cells with both percentages and raw counts. Use a sequential colormap for non-negative quantities. Use a diverging colormap centred at 0 for signed quantities such as correlations or Δ.

### Cited Findings
- scikit-learn's `ConfusionMatrixDisplay.from_predictions(..., normalize='true'|'pred'|'all')` makes normalisation explicit **[known; not re-fetched]**. [scikit-learn docs](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html).
- Matplotlib's colormap guide recommends perceptually uniform sequential maps (viridis and others) for ordered data, and diverging maps for data with a meaningful centre **[known; not re-fetched]**. [Matplotlib "Choosing Colormaps"](https://matplotlib.org/stable/users/explain/colors/colormaps.html).

### Inferences
- For correlation or Kendall-tau matrices, use `TwoSlopeNorm(vcenter=0)` or `vmin=-1, vmax=1` with a diverging map such as `RdBu_r`. Annotate values to 2 decimals, mask the redundant triangle, and order rows by clustering or by a meaningful variable. For a 2×2 binary confusion matrix, a table is often clearer than a heatmap.
- Never let the colormap autoscale differently across panels that are meant to be compared. Share `vmin`/`vmax` and use a single colorbar.

### Gaps
- No primary empirical study of confusion-matrix design was located.

---

## (B5) Layer-wise probing plots

### Takeaway
Raw probe accuracy per layer is not enough evidence. Plot it next to a control-task or selectivity curve, a majority or random baseline, and a random-initialisation model control, with seed CIs.

### Cited Findings
- Hewitt & Liang 2019, "Designing and Interpreting Probes with Control Tasks" (EMNLP). Control tasks pair word types with random outputs, so they can only be learned by the probe memorising. **Selectivity** is linguistic-task accuracy minus control-task accuracy. Popular probes on ELMo were not selective. Dropout did not improve MLP-probe selectivity, though other regularisation did. ELMo layer 1 gave slightly higher POS accuracy than layer 2, but layer 2 was substantially more selective, so the choice of "best layer" flips **[fetched abstract]**. [arXiv 1909.03368](https://arxiv.org/abs/1909.03368).

### Inferences
- Probing figure template: x = layer index; lines for probe accuracy (or AUC) with seed or bootstrap bands; a control-task or shuffled-label line; a random-init-model line; and a horizontal chance or majority line. Optionally add a second panel showing selectivity. Prefer linear probes and state probe capacity. When layers are compared, use paired CIs across layers on the same test items.

### Gaps
- Random-init controls (e.g., Zhang & Bowman 2018, Pimentel et al. 2020 on information-theoretic probing) were not researched in this session.

---

## (B6) t-SNE / UMAP pitfalls and what to report alongside

### Takeaway
2D embeddings are illustrations, not evidence. In them, cluster sizes, inter-cluster distances, and sometimes the clusters themselves are artefacts. Show several perplexities and seeds, and back any separability claim with metrics computed in the original space, such as kNN accuracy, silhouette, or a linear probe.

### Cited Findings
- Wattenberg, Viégas & Johnson 2016, "How to Use t-SNE Effectively" (Distill). Perplexity, typically 5–50 and below the number of points, strongly changes the picture, so try several values. Iterate until the layout is stable. Cluster sizes mean nothing, because t-SNE expands dense and contracts sparse clusters. Distances between clusters may mean nothing. Random noise can form apparent clumps at low perplexity. Shapes and topology need several views. Run multiple times to see which features are stable **[fetched]**. [Distill](https://distill.pub/2016/misread-tsne/).
- Chari & Pachter 2023, "The specious art of single-cell genomics" (PLOS Comp Biol). The mean Jaccard distance between 30-NN sets in 2D and in ambient space was above 0.7 for t-SNE and UMAP. Global neighbour-ranking correlations were ≤ 0.4, and some were reversed. Max/min distance ratios were inflated 4–200×. By Johnson–Lindenstrauss, preserving distances within 20% for 10,000 points would need at least 1,842 dimensions. An autoencoder can force the data into an "elephant" shape with comparable fidelity. The authors recommend analysing in the ambient space and treating 2D embeddings as cartoons, not analysis tools **[fetched]**. [PLOS Comp Biol](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011288).

### Inferences
- For hidden-state t-SNE plots: show a small grid of perplexities (e.g., 5/30/50) and seeds, or at least state them. Colour by label and avoid hand-drawn cluster outlines. Report kNN accuracy or a linear-probe AUC, plus silhouette score, computed in the **original** representation space, with CIs. Caption it as "qualitative illustration; distances and cluster sizes are not interpretable". PCA is linear and its axes are interpretable, which makes it a useful companion.

### Gaps
- No primary source was found for a specific standard "report silhouette/kNN alongside t-SNE" protocol in NLP. That recommendation is inferred from Chari & Pachter's ambient-space advice.

---

## (B7) Attention and saliency visualization caveats

### Takeaway
Do not present attention heatmaps or saliency maps as explanations without sanity checks. Attention weights can be swapped with little effect on outputs in some settings, and some saliency methods are insensitive to the model's weights.

### Cited Findings
- Jain & Wallace 2019, "Attention is not Explanation" (NAACL). Attention weights often correlate poorly with gradient-based and leave-one-out importance. Very different (adversarial) attention distributions can yield the same predictions **[known; not re-fetched]**. [ACL Anthology N19-1357](https://aclanthology.org/N19-1357/).
- Wiegreffe & Pinter 2019, "Attention is not not Explanation" (EMNLP). Whether attention counts as explanation depends on the definition. They propose tests, including a uniform-weights baseline, seed variance, and adversarial training under model-consistent constraints **[known; not re-fetched]**. [ACL Anthology D19-1002](https://aclanthology.org/D19-1002/).
- Adebayo et al. 2018, "Sanity Checks for Saliency Maps" (NeurIPS). Introduces model-parameter randomisation and data-label randomisation tests. Some popular methods, such as Guided Backprop, produce nearly the same maps on randomised models, so they behave like edge detectors **[known; not re-fetched]**. [arXiv 1810.03292](https://arxiv.org/abs/1810.03292).

### Inferences
- If token-level attention or attribution figures appear in the thesis, include a randomised-model comparison panel and state the aggregation over heads and layers. Use a sequential colormap with a fixed scale across examples, and label the figures "illustrative".

### Gaps
- These three papers were not re-fetched in this session.

---

## (B8) Score-distribution plots (histograms/KDE by class)

### Takeaway
Class-conditional score histograms show separability and threshold placement, but KDEs smear mass past bounds and depend on bandwidth. Use shared bins and an explicit normalisation, and show class counts.

### Cited Findings
- Weissgerber et al. found that histograms and other distribution-revealing plots are underused (8.0% of papers) relative to bar graphs **[fetched]**. [PLOS Biology](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.1002128).
- Wattenberg et al. and Chari & Pachter both show that visual impressions depend on smoothing or tuning parameters such as perplexity. The same holds by analogy for KDE bandwidth **[fetched]**. [Distill](https://distill.pub/2016/misread-tsne/); [PLOS Comp Biol](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011288).

### Inferences
- In matplotlib, use `ax.hist([s_pos, s_neg], bins=np.linspace(0,1,31), density=..., histtype='step')` with identical bins. Label whether the y-axis is counts or density; with class imbalance, density hides the imbalance and counts show it. Mark the decision threshold with `axvline`. If you use a KDE, clip it to [0, 1] or use a boundary-corrected or logit-space KDE, and state the bandwidth. An ECDF per class avoids binning and bandwidth choices entirely.

### Gaps
- No primary ML paper specifically on pitfalls of class-score histograms was found. This guidance is practitioner inference.
