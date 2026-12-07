# Foundational principles of scientific figure design and color (for NLP/ML papers and a LaTeX thesis)

Verification legend: **[V]** means I fetched the page in this session and checked the content. **[K]** means it is canonical content I know well but could not fetch this session (Nature Methods pages redirect to a login; there are no free primary texts for Tufte or Cleveland & McGill). The writer should treat [K] items as needing a spot-check before quoting them verbatim.

## Q1. Rougier, Droettboom & Bourne (2014), "Ten Simple Rules for Better Figures"

### Takeaway
The ten rules are audience, message, medium, captions, defaults, color, honesty, chartjunk, message over beauty, and tools. For matplotlib users the most actionable are Rule 5 (never ship the defaults) and Rule 6 (color must have a reason; no jet).

### Cited Findings
All items below are **[V]**, from [PLOS Comput Biol 10(9): e1003833, PMC4161295](https://pmc.ncbi.nlm.nih.gov/articles/PMC4161295/).
- **R1 Know your audience.** The general public needs only the most salient point. Students may need more context. A figure can be perceived differently from how it was meant.
- **R2 Identify your message.** Decide the figure's role and core message before you draw anything. A figure whose message is clear at first glance attracts attention. *Implication:* write the one-sentence takeaway first, and it can become the caption title (see Q6).
- **R3 Adapt the figure to the support medium.** Journal, poster and slides each need a different figure. Slides need simpler figures with thicker lines, bigger text and stronger contrast. *Implication:* do not reuse paper PDFs in a thesis defense deck without re-rendering them.
- **R4 Captions are not optional.** The caption explains how to read the figure and adds precision the graphic cannot. If exact numbers matter, put them in the text or label them on the figure.
- **R5 Do not trust the defaults.** Defaults are "good enough for any plot but they are best for none." Tune size, fonts, colors, line styles and ticks.
- **R6 Use color effectively.** Color "can be either your greatest ally or your worst enemy." If there is no reason for a color, use black or gray. Avoid jet/rainbow colormaps. Match sequential, diverging or qualitative maps to the data. Avoid many similar colors because of color blindness.
- **R7 Do not mislead the reader.** Use "the simplest type of plots that can convey your message." Beware automatic axis rescaling. Beware encoding by radius when area is perceived. Avoid pie and 3‑D charts.
- **R8 Avoid chartjunk.** Remove unnecessary colors, labels, backgrounds and grid lines, and "try to save ink." Some extras can be justified if the caption explains them, such as a shaded band marking a range.
- **R9 Message trumps beauty.** Readability comes first and beauty is optional. Learn your field's conventions. Be wary of web graphics that favor aesthetics over content.
- **R10 Get the right tool.** The plotting tool need not be the analysis tool. The paper names Matplotlib, R, Inkscape, TikZ/PGF, GIMP, ImageMagick, D3.js, Cytoscape and Circos.

### Inferences
- For an ACL paper, R3 and R5 together mean: set the figure size to the real column width (about 3.3 in single-column for ACL), set font sizes to roughly match the body text, and export vector PDF.

### Gaps
- The paper gives no numeric thresholds (font sizes, line widths, DPI).

## Q2. Nature Methods "Points of View" (Bang Wong, Martin Krzywinski and others)

### Takeaway
The series has 41 columns (2010–2016). Their consistent advice: use salience (contrast, color, size) only for what matters; group elements with Gestalt cues (proximity, similarity, enclosure, connection) and not with boxes and lines; use negative space; choose colorblind-safe palettes; prefer dot or box plots to bar charts for distributions.

### Cited Findings
- **Full index with links [V].** The [Methagora index](https://blogs.nature.com/methagora/2013/07/data-visualization-points-of-view.html) credits Bang Wong, Martin Krzywinski, Nils Gehlenborg, Cydney Nielsen, Noam Shoresh, Rikke Schmidt Kjærgaard, Erica Savig and Alberto Cairo. Key columns:

  | Topic | Date | Link |
  |---|---|---|
  | Color coding | Aug 2010 | [nmeth0810-573](https://www.nature.com/nmeth/journal/v7/n8/full/nmeth0810-573.html) |
  | Design of data figures | Sep 2010 | [nmeth0910-665](https://www.nature.com/nmeth/journal/v7/n9/full/nmeth0910-665.html) |
  | Salience | Oct 2010 | [nmeth1010-773](https://www.nature.com/nmeth/journal/v7/n10/full/nmeth1010-773.html) |
  | Gestalt principles part 1 | Nov 2010 | [nmeth1110-863](https://www.nature.com/nmeth/journal/v7/n11/full/nmeth1110-863.html) |
  | Gestalt principles part 2 | Dec 2010 | [nmeth1210-941](https://www.nature.com/nmeth/journal/v7/n12/full/nmeth1210-941.html) |
  | Negative space | Jan 2011 | [nmeth0111-5](https://www.nature.com/nmeth/journal/v8/n1/full/nmeth0111-5.html) |
  | Typography | Apr 2011 | [nmeth0411-277](https://www.nature.com/nmeth/journal/v8/n4/full/nmeth0411-277.html) |
  | Color blindness | Jun 2011 | [nmeth.1618](https://www.nature.com/nmeth/journal/v8/n6/full/nmeth.1618.html) |
  | Avoiding color | Jul 2011 | [nmeth.1642](https://www.nature.com/nmeth/journal/v8/n7/full/nmeth.1642.html) |
  | Simplify to clarify | Aug 2011 | [nmeth.1660](https://www.nature.com/nmeth/journal/v8/n8/full/nmeth.1660.html) |
  | Arrows | Sep 2011 | [nmeth.1676](https://www.nature.com/nmeth/journal/v8/n9/full/nmeth.1676.html) |
  | Layout | Oct 2011 | [nmeth.1711](https://www.nature.com/nmeth/journal/v8/n10/full/nmeth.1711.html) |
  | Salience to relevance | Nov 2011 | [nmeth.1762](https://www.nature.com/nmeth/journal/v8/n11/full/nmeth.1762.html) |
  | Heat maps | Mar 2012 | [nmeth.1902](https://www.nature.com/nmeth/journal/v9/n3/full/nmeth.1902.html) |
  | Mapping quantitative data to color | Aug 2012 | [nmeth.2134](https://www.nature.com/nmeth/journal/v9/n8/full/nmeth.2134.html) |
  | Into the third dimension | Sep 2012 | [nmeth.2151](https://www.nature.com/nmeth/journal/v9/n9/full/nmeth.2151.html) |
  | Power of the plane | Oct 2012 | [nmeth.2186](https://www.nature.com/nmeth/journal/v9/n10/full/nmeth.2186.html) |
  | Axes, ticks and grids | Mar 2013 | [nmeth.2337](https://www.nature.com/nmeth/journal/v10/n3/full/nmeth.2337.html) |
  | Labels and callouts | Apr 2013 | [nmeth.2405](https://www.nature.com/nmeth/journal/v10/n4/full/nmeth.2405.html) |
  | Elements of visual style | May 2013 | [nmeth.2444](https://www.nature.com/nmeth/journal/v10/n5/full/nmeth.2444.html) |
  | Plotting symbols | Jun 2013 | [nmeth.2490](https://www.nature.com/nmeth/journal/v10/n6/full/nmeth.2490.html) |
  | Storytelling | Aug 2013 | [nmeth.2571](https://www.nature.com/nmeth/journal/v10/n8/full/nmeth.2571.html) |
  | Bar charts and box plots | Feb 2014 | [nmeth.2807](https://www.nature.com/nmeth/journal/v11/n2/full/nmeth.2807.html) |
  | Pathways | Jan 2016 | [nmeth.3699](https://www.nature.com/nmeth/journal/v13/n1/full/nmeth.3699.html) |

- **Color blindness [K].** Wong recommends a palette that stays distinguishable for deuteranopes and protanopes. It is the Okabe & Ito palette: black #000000, orange #E69F00, sky blue #56B4E9, bluish green #009E73, yellow #F0E442, blue #0072B2, vermillion #D55E00, reddish purple #CC79A7. For two-channel fluorescence images he suggests magenta/green instead of red/green. [Column](https://www.nature.com/nmeth/journal/v8/n6/full/nmeth.1618.html)
- **Color coding / Mapping quantitative data to color [K].** Hue is good for categories but poor for quantity. Encode quantity with lightness or saturation in one hue, and avoid rainbow because it lacks a perceptual order. [Color coding](https://www.nature.com/nmeth/journal/v7/n8/full/nmeth0810-573.html); [Mapping quantitative data](https://www.nature.com/nmeth/journal/v9/n8/full/nmeth.2134.html)
- **Avoiding color [K].** Before adding color, try other ways to separate or group: position, proximity, shape, line style, labels. [Column](https://www.nature.com/nmeth/journal/v8/n7/full/nmeth.1642.html)
- **Gestalt parts 1–2 [K].** Part 1 covers proximity, similarity, enclosure (and connection). Part 2 covers continuity, closure, figure/ground. The practical rule is to group by spacing and shared color or shape rather than by drawing boxes, and to use connection or enclosure sparingly because they dominate other cues. [Part 1](https://www.nature.com/nmeth/journal/v7/n11/full/nmeth1110-863.html); [Part 2](https://www.nature.com/nmeth/journal/v7/n12/full/nmeth1210-941.html)
- **Salience / Salience to relevance [K].** The eye goes first to high-contrast, saturated or large elements. Make the most important data the most salient. De-emphasize axes, gridlines and reference data with gray and thin lines. [Salience](https://www.nature.com/nmeth/journal/v7/n10/full/nmeth1010-773.html); [Salience to relevance](https://www.nature.com/nmeth/journal/v8/n11/full/nmeth.1762.html)
- **Negative space / Layout [K].** Use white space to separate groups instead of rules and boxes. Align elements on a grid. Keep a consistent reading order (left to right, top to bottom). [Negative space](https://www.nature.com/nmeth/journal/v8/n1/full/nmeth0111-5.html); [Layout](https://www.nature.com/nmeth/journal/v8/n10/full/nmeth.1711.html)
- **Typography [K].** Use one sans-serif typeface across all figures. Use few sizes and weights, show hierarchy through size and weight, and avoid all caps and underlining. [Column](https://www.nature.com/nmeth/journal/v8/n4/full/nmeth0411-277.html)
- **Arrows [K].** Arrows carry many meanings (direction, flow, pointing, causation), so use them consistently within a figure and do not overload them. [Column](https://www.nature.com/nmeth/journal/v8/n9/full/nmeth.1676.html)
- **Simplify to clarify [K].** Remove or mute elements that do not serve the message. Show only the necessary level of detail. [Column](https://www.nature.com/nmeth/journal/v8/n8/full/nmeth.1660.html)
- **Axes, ticks and grids; Labels and callouts; Plotting symbols [K].** Use few ticks and light or no grids. Label directly next to the data instead of using legends. Choose symbols that stay distinguishable when they overlap: open versus filled shapes, and distinct shapes. [Axes](https://www.nature.com/nmeth/journal/v10/n3/full/nmeth.2337.html); [Labels](https://www.nature.com/nmeth/journal/v10/n4/full/nmeth.2405.html); [Symbols](https://www.nature.com/nmeth/journal/v10/n6/full/nmeth.2490.html)
- **Bar charts and box plots [K].** Bar charts suit counts and totals. For distributions, show box plots or the individual points, because a bar with an error bar hides the data's distribution. [Column](https://www.nature.com/nmeth/journal/v11/n2/full/nmeth.2807.html)
- **Heat maps [K].** Cluster or order the rows and columns, choose a perceptual colormap, and be aware that a cell's perceived color depends on its neighbors. [Column](https://www.nature.com/nmeth/journal/v9/n3/full/nmeth.1902.html). Crameri et al. make the same point about connected tiles **[V]** ([PMC7595127](https://pmc.ncbi.nlm.nih.gov/articles/PMC7595127/)).
- **Pathways [K].** Use consistent glyphs and an arrow grammar, and lay diagrams out so that flow runs in one dominant direction. [Column](https://www.nature.com/nmeth/journal/v13/n1/full/nmeth.3699.html)

### Inferences
- For a method or pipeline figure in an ACL paper: use one dominant flow direction, one arrow meaning, grouping by proximity and light background tint (not heavy boxes), and one accent color for the novel component.

### Gaps
- I could not fetch any column text: nature.com redirected to the IDP login. Per-column recommendations marked [K] come from my knowledge of the series and should be checked against the columns before they are quoted.

## Q3. Tufte, Cleveland & McGill, and later research that qualifies them

### Takeaway
The perceptual ranking puts position on a common scale first, then length, then angle/slope, then area, then volume/color. It still holds and is the strongest single basis for choosing a chart type. Tufte's minimalism is a good default, but later studies show that some "junk" does not hurt comprehension and can aid memorability. For papers, where accuracy matters more than recall, minimalism still wins.

### Cited Findings
- **Tufte [K].** Sources are *The Visual Display of Quantitative Information* (1983/2001), *Envisioning Information*, and *Beautiful Evidence*.
  - Maximize the data-ink ratio: erase non-data ink and redundant data ink.
  - Avoid chartjunk: moiré hatching, heavy grids, decorative "ducks."
  - Small multiples: repeat the same design with the same axes across subsets.
  - Lie Factor = (size of effect shown in graphic) / (size of effect in data). It should be about 1.
  - Sparklines are "small, intense, word-sized graphics."
  - [Tufte's site](https://www.edwardtufte.com/)
- **Cleveland & McGill 1984 [K].** "Graphical Perception: Theory, Experimentation, and Application to the Development of Graphical Methods" (JASA 79:531–554). Ranking from most to least accurate:
  1. Position on a common scale
  2. Position on non-aligned scales
  3. Length, direction, angle
  4. Area
  5. Volume, curvature
  6. Shading, color saturation

  *Implications:* dot plots and bar charts beat pie charts. Align panels so comparisons are along a common scale. Avoid stacked bars when you need to compare the upper segments, because those sit on non-aligned baselines.
- **Heer & Bostock CHI 2010 [V, partial].** "Crowdsourcing Graphical Perception: Using Mechanical Turk to Assess Visualization Design." It replicated Cleveland & McGill's proportional-judgment experiment (Exp. 1A), adding angle and circular-area conditions. It also ran new experiments on rectangular-area judgments (treemaps, cartograms; Exp. 1B), gridline alpha contrast (Exp. 2), and chart size and gridline spacing (Exp. 3). [Paper PDF](https://homes.cs.washington.edu/~jheer/files/2010-MTurk-CHI.pdf); [Stanford HCI page](https://hci.stanford.edu/publications/paper.php?id=142). A 2022 re-analysis ("The Risks of Ranking") found broad agreement with prior rankings but large individual differences. [arXiv 2212.10533](https://arxiv.org/pdf/2212.10533)
- **Pie charts: Skau & Kosara, EuroVis 2016 [V, abstract level].** Pie and donut charts encode data by arc length, center angle and area. Both studies found angle to be the *least* important cue, and donut charts were as accurate as pies. This qualifies the usual "people read pies by angle" argument but does not make pies better than bars. [Tableau Research page](https://www.tableau.com/research/publications/arcs-angles-or-areas-individual-data-encodings-pie-and-donut-charts); [PDF](https://tableau.com/sites/default/files/2023-01/Skau-EuroVis-2016.pdf)
- **Borkin et al., InfoVis 2013, "What Makes a Visualization Memorable?" [V, via secondary summaries].** Unusual chart types and visually dense or cluttered designs were *more* memorable than common bar and line charts. Borkin warns that "A memorable visualization is not necessarily a good visualization." [Paper PDF](https://vcg.seas.harvard.edu/files/pfister/files/infovis_borkin-128-camera_ready_0.pdf); [Harvard SEAS news](https://seas.harvard.edu/news/2013/10/what-makes-data-visualization-memorable)
- **Bateman et al., CHI 2010, "Useful Junk?" [V, via summaries].** Embellished charts were interpreted about as accurately as plain ones and were recalled better long-term. Gelman disputed reading this as "chartjunk is better." [PDF](https://vis.csail.mit.edu/classes/6.859/readings/pdfs/Bateman-UsefulJunk.pdf); [Gelman critique](https://statmodeling.stat.columbia.edu/2010/05/17/is_chartjunk_re/)
- **Wilke [V]** agrees with Cleveland & McGill on area: "human perception primarily judges distances and not areas," so prefer bars to pies and treemaps when precise comparison matters. [Proportional ink](https://clauswilke.com/dataviz/proportional-ink.html)

### Inferences
- **Disagreement:** Tufte's maximal data-ink stance conflicts with Bateman and Borkin on memorability. Papers are read for accurate comparison, so follow Tufte and Cleveland but do not strip away labels, gridlines that aid lookup, or annotations. Wong's "salience" columns and Rougier R8 allow purposeful non-data ink.

### Gaps
- I could not extract Heer & Bostock's numeric recommendations on chart height and gridline spacing (the PDF did not parse). Exact Borkin and Bateman effect sizes were not verified from primary text.

## Q4. Munzner, Wilke, Healy, Schwabish

### Takeaway
Munzner gives the decision rule. Use position for the most important attribute. Use magnitude channels for ordered data and identity channels (hue, shape, region) for categories. Wilke gives the most concrete, citable do's and don'ts.

### Cited Findings
- **Munzner, *Visualization Analysis & Design* (2014), Ch. 5 "Marks and Channels" [K].**
  - *Expressiveness principle:* the visual encoding should express all of, and only, the information in the data attributes. For example, do not map categorical data to an ordered channel.
  - *Effectiveness principle:* the importance of an attribute should match the salience of its channel.
  - Magnitude channels (for ordered data), best to worst: position on a common scale; position on unaligned scales; length (1D size); tilt/angle; area (2D size); depth (3D position); color luminance; color saturation; curvature; volume.
  - Identity channels (for categorical data): spatial region; color hue; motion; shape.
  - Free slides and lecture videos are on the [book page](https://www.cs.ubc.ca/~tmm/vadbook/) **[V that the resources exist]**: Ch. 5 videos at [Part I](https://youtu.be/xplSAMwlTmY) and [Part II](https://youtu.be/xP1J_FKx9JM).
- **Wilke, *Fundamentals of Data Visualization* [V]:**
  - **Proportional ink:** "The sizes of shaded areas … need to be proportional to the data values they represent." Bars on a linear scale must start at 0. Bars on a log scale represent ratios and start at 1. For amounts on a log scale, use dots instead of bars. [Ch. 17](https://clauswilke.com/dataviz/proportional-ink.html)
  - **Color pitfalls:** Use about 3–5 categories ideally. Beyond about 8, use direct labels instead of colors. Do not color for its own sake. Avoid large saturated fills. "The rainbow color scale is not an appropriate scale to visualize continuous data." Test figures in a CVD simulator; do not just trust a "safe" palette. Colors are easier to tell apart on large areas than on thin lines. [Ch. 19](https://clauswilke.com/dataviz/color-pitfalls.html)
  - **Color basics:** Color has three uses: qualitative (equal visual weight, no implied order; Okabe–Ito is the book's default), sequential or diverging (even perceptual steps; diverging is two balanced sequential scales with a light midpoint), and accent (muted base colors plus one strong highlight). [Ch. 4](https://clauswilke.com/dataviz/color-basics.html)
  - **Multi-panel figures:** Use the same axis ranges across small multiples, and if that is impossible, say so in the caption. Order panels logically. Label compound-figure panels a, b, c from the top left, in an understated style. Use consistent colors, symbols and category order across panels. Align axes precisely. [Ch. 21](https://clauswilke.com/dataviz/multi-panel-figures.html)
  - **Other chapters [K]:**
    - [Overlapping points](https://clauswilke.com/dataviz/overlapping-points.html): use transparency, jitter, 2D density or hex bins.
    - [Visualizing uncertainty](https://clauswilke.com/dataviz/visualizing-uncertainty.html): always state what error bars represent (SD, SE or CI). Graded error bars and distributions beat single bars.
    - [Don't go 3D](https://clauswilke.com/dataviz/no-3d.html): no gratuitous 3D, because projection distorts.
    - [Redundant coding](https://clauswilke.com/dataviz/redundant-coding.html): pair color with shape or line type, and use direct labels instead of legends.
    - [Balance data and context](https://clauswilke.com/dataviz/balance-data-context.html): use light grids only when they aid lookup.
- **Healy, *Data Visualization: A Practical Introduction* [K]** ([socviz.co](https://socviz.co/)). Ch. 1 "Look at data" distinguishes bad taste, bad data and bad perception. Lessons: aspect ratio changes perceived slopes (cf. Cleveland's banking to 45°); ambiguous comparisons appear when values sit on non-aligned scales; dual y-axes are easily abused. Not verified this session.
- **Schwabish, *Better Data Visualizations* (2021) [K].** Principles: show the data, reduce clutter, integrate graphics and text (active titles, direct labels, annotations), avoid the "spaghetti chart," start with gray and add color for emphasis. Not verified this session.

### Inferences
- A chart-choice rule for ML results tables turned figures: methods × benchmarks → dot plot or grouped bars on a common scale. Many models → sorted dot plot ("Cleveland dot plot"). Distributions across seeds → strip, box or violin plot with points. Metrics over training → line chart with consistent hue per model plus redundant line style.

### Gaps
- I did not access Munzner, Healy or Schwabish text directly. Munzner's ranking comes from memory of Fig. 5.6 and should be checked against the slides PDF.

## Q5. Color: palette types, perceptual uniformity, CVD-safe palettes, how many colors, grayscale

### Takeaway
Use Okabe–Ito or Paul Tol "bright" for categories, with no more than about 7–8 hues (ideally 3–5). Use viridis or cividis (or a Crameri map such as batlow) for sequential data. Use a balanced diverging map with a light midpoint only when there is a meaningful center. Never use jet. Always include a colorbar. Pair color with a second channel, because diverging and most qualitative palettes do not survive grayscale.

### Cited Findings
- **Crameri, Shephard & Heron 2020, *Nat Commun* 11:5444, "The misuse of colour in science communication" [V].** [Article](https://www.nature.com/articles/s41467-020-19160-7); [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC7595127/)
  - Non-uniform maps such as rainbow distort data, with errors exceeding "seven percent of the displayed data variation."
  - Rainbow creates false boundaries. Its brightest color (yellow) sits mid-scale, and its green band has low contrast.
  - Color-vision deficiency affects "0.5% of women and 8% of men."
  - Rainbow loses meaning in grayscale. Maps with monotonic lightness survive.
  - Google's Turbo is still non-uniform in lightness.
  - Recommended maps: Scientific Colour Maps (batlow, vik, lajolla…), cividis, matplotlib viridis/magma/plasma/inferno, cmocean, CET (with a caveat), and ColorBrewer (discrete only).
  - Rules: always include a colour bar; do not stretch or alter published maps; for data diverging around a value use a diverging or multi-sequential map; red and green should not share similar lightness; put gaps between heatmap tiles.
  - The paper gives no quantitative prevalence statistic for rainbow use, only "commonplace."
- **Paul Tol's notes [V]** ([SRON page](https://sronpersonalpages.nl/~pault/)). All palettes below are colourblind-safe.

  | Scheme | Hex codes | Notes |
  |---|---|---|
  | Bright (default) | #4477AA #EE6677 #228833 #CCBB44 #66CCEE #AA3377 #BBBBBB | Main scheme for lines and labels; poor in grayscale |
  | High-contrast | #004488 #DDAA33 #BB5566 | Works in grayscale; pair with line types |
  | Vibrant | #EE7733 #0077BB #33BBEE #EE3377 #CC3311 #009988 #BBBBBB | |
  | Muted | #CC6677 #332288 #DDCC77 #117733 #88CCEE #882255 #44AA99 #999933 #AA4499 | Bad-data color #DDDDDD |
  | Light | #77AADD #EE8866 #EEDD88 #FFAABB #99DDFF #44BB99 #BBCC33 #AAAA00 #DDDDDD | For cell backgrounds, not lines |

  - Qualitative schemes work for up to about 9 colors. Beyond that, use a banded sequential or discrete rainbow scheme.
  - Diverging: Sunset, Nightfall, BuRd and PRGn are CVD-safe, but "all diverging schemes fail after greyscale conversion."
  - Sequential: Iridescent and YlOrBr survive grayscale and print.
  - Smoothness matters more than the number of colors.
- **Okabe–Ito hex codes [K]:** #000000, #E69F00, #56B4E9, #009E73, #F0E442, #0072B2, #D55E00, #CC79A7. This is Wilke's default ([color basics](https://clauswilke.com/dataviz/color-basics.html)) and the palette in Wong's [color-blindness column](https://www.nature.com/nmeth/journal/v8/n6/full/nmeth.1618.html). The originating site is Okabe & Ito, "Color Universal Design" (jfly). Yellow #F0E442 is weak on white for thin lines.
- **Borland & Taylor 2007, "Rainbow Color Map (Still) Considered Harmful," IEEE CG&A 27(2) [K].** Rainbow has no perceptual ordering, creates artificial boundaries, hides real detail, and was shown to reduce accuracy in diagnostic tasks. Not fetched.
- **Viridis and cividis [K].** Viridis became matplotlib's default in v2.0 (perceptually uniform, CVD-friendly, monotonic lightness). Cividis (Nuñez et al. 2018, PLOS ONE) is optimized for CVD viewers. Crameri lists both as acceptable [V].
- **How many categorical colors [V]:** Wilke says 3–5 is ideal and more than about 8 should become direct labels. Tol says up to about 9. Rougier says avoid many similar colors. *Disagreement is minor:* about 8 is the consensus ceiling, and fewer is better for thin lines.

### Inferences
- matplotlib recipe:
  - `plt.rcParams['axes.prop_cycle'] = cycler(color=[Okabe–Ito or Tol bright])`
  - Use `cmap='viridis'` or `'cividis'` for sequential data and `'RdBu_r'`/`'PuOr'` (or Tol BuRd) with `TwoSlopeNorm(vcenter=0)` for diverging data.
  - Add marker or linestyle redundancy for grayscale printing of the thesis.
  - Check figures with a CVD simulator such as Coblis or `colorspacious`.

### Gaps
- I did not fetch Borland & Taylor or Nuñez et al. directly. The Okabe–Ito hex values were not verified in a fetched page this session, though they are widely reproduced.

## Q6. Captions and titles

### Takeaway
In a paper or thesis the figure title goes in the caption, not on the plot. The caption's first sentence should be a title or assertion. The rest should explain how to read the figure: encodings, what error bars mean, n, and any non-obvious scale choices.

### Cited Findings
- **Wilke [V]** ([Ch. 22](https://clauswilke.com/dataviz/figure-titles-captions.html)):
  - "Every figure needs a title." In documents with caption blocks, put the title "as the first element of each caption block, not on top of the figures."
  - The title can be an assertion, e.g. "The most developed countries are the least corrupt."
  - Axis and legend titles must state units for numerical variables. Omit them only when the labels are self-explanatory.
  - "It is a bad practice to make your readers guess what you mean."
  - Table captions go *above* tables and figure captions *below*.
  - Table rules: no vertical lines; no horizontal lines between data rows; left-align text and right-align numbers with consistent decimals. This matches LaTeX `booktabs` practice.
- **Rougier R4 [V]:** the caption explains how to read the figure and adds precision the graphic cannot. [PMC4161295](https://pmc.ncbi.nlm.nih.gov/articles/PMC4161295/)
- **Wilke multi-panel [V]:** if axis scales differ across panels, state it in the caption. [Ch. 21](https://clauswilke.com/dataviz/multi-panel-figures.html)
- **Crameri [V]:** always include a colorbar, because a colormap is unreadable without one. [PMC7595127](https://pmc.ncbi.nlm.nih.gov/articles/PMC7595127/)
- **Wilke uncertainty [K]:** state whether error bars are SD, SE or CI and give n. [Ch. 16](https://clauswilke.com/dataviz/visualizing-uncertainty.html)

### Inferences
- An ACL caption template: "**Assertion title.** What is plotted (x, y, units); what colors/markers encode; what error bars are (e.g., 95% bootstrap CI over 5 seeds); dataset or split; any note on axis truncation or log scale."

### Gaps
- I did not fetch Nature's formal figure-guide page. Its caption requirements (title sentence, then a description of all panels, defining error bars and n) are [K].
