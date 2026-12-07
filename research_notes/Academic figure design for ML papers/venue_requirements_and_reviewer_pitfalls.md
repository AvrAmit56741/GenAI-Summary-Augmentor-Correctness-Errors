# Venue figure requirements, accessibility guidance, and common reviewer complaints about figures (ML/NLP)

Researched 2026-12-08. All quotes were fetched from the live pages on that date unless the entry says otherwise. "Search-summary" marks a fact that came from a search-result digest rather than a full fetch of the page, so it is less certain.

## Q1. ACL / ARR / EMNLP / NAACL: formatting, accessibility, aclpubcheck, Responsible NLP checklist

### Takeaway
ACL's binding figure rules are in the ACLPUB formatting guidelines (https://acl-org.github.io/ACLPUB/formatting.html), which every ACL-family venue uses, including ARR, EMNLP and NAACL. They require captions below both figures and tables, all fonts embedded, figure text at the document font size "whenever possible", no reliance on color alone, vector graphics preferred, and A4 paper. They also require a Limitations section that may not contain figures. Accessibility guidance such as alt text is advisory only and comes from 2020–2022 blogs. ARR checklist item C3 requires saying whether a result is a single run or an aggregate such as max or mean.

### Cited Findings
**ACLPUB formatting guidelines (current; applies to ARR, ACL, EMNLP and NAACL)** — [ACLPUB formatting](https://acl-org.github.io/ACLPUB/formatting.html)
- Captions: "Captions should be placed below figures/tables, in 10 point roman type." "Captions that are one line are centered. Captions longer than one line are left-aligned." Format: "Figure 1: Caption of the Figure." / "Table 1: …". NOTE: ACL puts table captions BELOW tables too. This differs from the "tables captioned above" convention of many other venues.
- Fonts: "Please make sure that your PDF file embeds all necessary fonts, especially for tree diagrams, symbols, and Asian languages." "If your paper includes PDF graphics, these files must also have embedded fonts."
- Font size: "For any text or numbers in tables and figures, whenever possible, please use the font size of the document text." "Submissions that abuse the font size or spacing for figures/tables, or use non-human-visible text, may be desk rejected."
- Color: the guidelines strongly encourage grayscale readability, for color-blind readers and for black-and-white printing. "Color is not forbidden, but authors should ensure that tables and figures do not rely solely on color".
- Placement: "Place figures and tables in the paper near where they are first discussed, rather than at the end, if possible." "Figures and tables must be at least one column wide; wrapped text within a column is not permitted." "all figures and tables that are part of the main text must fit within these page limits."
- Graphics format: vector formats (PDF, EPS) are preferred. Low-resolution or heavily compressed GIF and JPEG images should be avoided.
- Margins and paper: all four margins are 2.5 cm. "All text except for page numbers must fit within the margins." "All papers must use A4 paper format (21 cm x 29.7 cm)."
- Limitations: "ACL currently requires all submissions to have a section titled “Limitations”". "It may not contain any additional experiments, figures or analysis." It goes after the conclusion and before the references, and it does not count toward the page limit.
- Accessibility: "Please prioritise the accessibility of your paper." The guidelines link to the ACL 2020 accessibility tips. They do not mention alt text.

**ACL 2020 "Accessibility for Camera-Ready Papers" blog** — [acl2020.org blog](https://acl2020.org/blog/accessibility-for-camera-ready/). The fetch returned 404, so the points below come from a search summary.
- Asks authors to use high-resolution images and legible fonts in figures.
- Points to colorblind-friendly palettes in seaborn, bokeh and ggplot2, and to Color Oracle for simulating color vision deficiency.
- Asks for alt text on all visuals, including tables, charts and diagrams, and asks that it say what matters in each visual rather than restating the caption.

**NAACL 2022 accessibility blog** — [2022.naacl.org poster/talk accessibility](https://2022.naacl.org/blog/poster-talk-accessibility-quality-inclusivity) (search summary). It strongly encourages grayscale readability for colorblind readers and for paper printing, and links to colorblind-inclusive palettes. The URL I guessed for a separate "making-paper-accessible" post returned 404.

**aclpubcheck** — [github.com/acl-org/aclpubcheck](https://github.com/acl-org/aclpubcheck)
- The README says it "automatically detects common formatting problems in papers using the LaTeX style files for ACL venues, including font errors, author formatting errors, margin violations, outdated citations, and other issues."
- It saves annotated PNG pages that show margin errors. By default it "ensures that a margin of approximately 2 cm at the bottom of each page is left blank", and `--disable_bottom_check` turns this off. It also warns about wrong author names or author lists in citations, checked against the ACL Anthology, DBLP and arXiv.
- It is intended for camera-ready versions, because line numbers in review versions cause spurious margin errors. The README does not explicitly list Type 3 or embedded-font checks.

**ARR Responsible NLP Research Checklist** ("Updated for ARR October 2024 cycle") — [aclrollingreview.org/responsibleNLPresearch](https://aclrollingreview.org/responsibleNLPresearch/)
- A1: "Did you describe the limitations of your work?" Guidance includes "Point out any strong assumptions and how robust your results are to violations of these assumptions" and "Reviewers will be specifically instructed to not penalize honesty concerning limitations."
- C1 asks for the number of parameters, the total computational budget (e.g., GPU hours) and the computing infrastructure.
- C2: "Did you discuss the experimental setup, including hyperparameter search and best-found hyperparameter values?" Guidance includes "report the results of such experiments, even if they were stopped early or didn’t lead to your best results" and "Report which dataset was used to determine the hyperparameters."
- C3: "Did you report descriptive statistics about your results" (e.g., error bars around results, or summary statistics from multiple experiment sets). Guidance includes "is it transparent whether you are reporting the max, mean, etc. or just a single run?", "In all cases, when a result is reported, it should be clear if it is from a single run" and "When reporting a result on a test set, be sure to report a result of the same model on the validation set".

### Inferences
- For an ACL-family paper, every plotted number should either be marked as a single run or carry a stated aggregate (mean ± sd over n seeds). Otherwise item C3 is hard to answer "yes".
- The Limitations section cannot hold a figure, so any limitation analysis that needs a plot must go in the main text or an appendix.
- Matching figure text to the 10–11 pt body font is the official target, which is stricter than Nature's 5–7 pt (see Q3).

### Gaps
- I found no current, binding ACL or ARR policy that requires alt text in 2024–2026; ICML 2024 and UIST 2026 do require or ask for it (see below). I could not fetch the full text of the ACL 2020 and NAACL 2022 blogs (404), so their LaTeX alt-text instructions (pdfcomment, \pdftooltip) are unverified here.
- Wording of the exact parenthetical in C3 ("e.g., error bars around results…") was cut off in the fetch. Check it on the page.

## Q2. NeurIPS, ICML and ICLR: statistical significance, accessibility, fonts

### Takeaway
The NeurIPS checklist (item 7, current 2026 version) is the most precise official rule for error bars. It requires stating what variability the bars capture, how they were computed, the assumptions made, and whether they show sd or se. It allows 1-sigma bars if labeled, prefers 2-sigma over an unverified "96% CI", and warns against symmetric bars that go out of range. NeurIPS requires Type 1 or embedded TrueType fonts and sends back PDFs with Type 3 fonts. The ICML 2024 accessibility page is the strongest official accessibility guidance: figure fonts no smaller than the caption font, no reliance on color alone, and alt text for all visuals.

### Cited Findings
**NeurIPS Paper Checklist, item 7 "Experiment Statistical Significance" (2026 version on the page)** — [neurips.cc PaperChecklist](https://neurips.cc/public/guides/PaperChecklist)
- Question: "Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?"
- Guidelines (quotes; the fetch tool split long sentences, so short connecting phrases are paraphrased):
  - "The answer NA means that the paper does not include experiments."
  - "The authors should answer "Yes" if the results are accompanied by error bars, confidence intervals, or statistical significance tests, at least for the experiments that support the main claims of the paper." (The tail of this sentence is reconstructed from the paraphrase.)
  - "The factors of variability that the error bars are capturing should be clearly stated (for example, train/test split, initialization, random drawing of some parameter, or overall run with given experimental conditions)."
  - "The method for calculating the error bars should be explained (closed form formula, call to a library function, bootstrap, etc.)"
  - "The assumptions made should be given (e.g., Normally distributed errors)."
  - "It should be clear whether the error bar is the standard deviation or the standard error of the mean."
  - "It is OK to report 1-sigma error bars, but one should state it. The authors should preferably report a 2-sigma error bar than state that they have a 96% CI, if the hypothesis of Normality of errors is not verified."
  - "For asymmetric distributions, the authors should be careful not to show in tables or figures symmetric error bars that would yield results that are out of range (e.g. negative error rates)."
  - "If error bars are reported in tables or plots, The authors should explain in the text how they were computed and reference the corresponding figures or tables in the text."
- Related items: 5 (open code/data), 6 (training details, splits, hyperparameters), 8 (compute resources).

**NeurIPS formatting and Call for Papers**
- NeurIPS 2025 CfP: "The main text of a submitted paper is limited to nine content pages, including all figures and tables." "Submissions that violate the NeurIPS style (e.g., by decreasing margins or font sizes) or page limits may be rejected." "Authors are required to complete a paper checklist." Camera-ready versions get one extra page. — [NeurIPS 2025 CfP](https://neurips.cc/Conferences/2025/CallForPapers)
- Fonts (from the style-file formatting instructions, search summary): a submission must contain only Type 1 or embedded TrueType fonts, and "If your file contains type 3 fonts or non embedded TrueType fonts, we will ask you to fix it." The instructions say to generate the PDF directly with pdflatex and to check fonts with `pdffonts` or Acrobat's Document Properties. They warn that xfig patterned fills and \bbold use bitmap fonts. — [NeurIPS 2023 Style Files](https://neurips.cc/Conferences/2023/PaperInformation/StyleFiles); [Formatting Instructions For NeurIPS 2024 (arXiv HTML copy)](https://arxiv.org/html/2506.18027v1); [NeurIPS 2026 template on Overleaf](https://www.overleaf.com/latex/templates/formatting-instructions-for-neurips-2026/bjdwqfdkyftc.pdf). The search summary says the 2026 guide repeats the same requirement.
- NeurIPS 2025 reviewer guidelines: reviewers are asked "Is the submission clearly written? Is it well organized?" "a superbly written paper provides enough information for an expert reader to reproduce its results." "Feel free to use the NeurIPS paper checklist … as a tool when preparing your review." "Remember that answering "no" to some questions is typically not grounds for rejection." The guidelines give no figure-specific advice. — [NeurIPS 2025 Reviewer Guidelines](https://neurips.cc/Conferences/2025/ReviewerGuidelines)

**ICML 2024 "Making ICML Papers, Talks, and Posters Accessible and Inclusive"** — [icml.cc/Conferences/2024/AccessiblePapersAndTalks](https://icml.cc/Conferences/2024/AccessiblePapersAndTalks)
- "Create figures that are high contrast and high resolution, so they remain clear when zooming in."
- "Ensure that fonts are sufficiently large, especially in figures." "The font size in figures should be no smaller than the font size of the caption of the figure."
- "Choose color schemes that can be easily identified by people with all types of color vision". "Do not rely on color to convey information". "use a combination of different shapes, positions, line types, and coloring patterns."
- "Add alternative text to all figures, tables, charts, images, diagrams, and other visuals in your paper." "Use plain, concise language that captures both the content and the function of the visuals in the paper." "Highlight the aspects of the visuals that are salient to the paper, rather than merely describing the visuals or repeating their captions."
- Recommended resources: the SIGACCESS "Describing Figures" guide; worked examples in Appendix F of the 2kenize paper (arXiv 2005.03375); Color Universal Design (jfly); AudioEye's "How to Design for Color Blindness".

**ICLR 2025 Reviewer Guide** — [iclr.cc/Conferences/2025/ReviewerGuide](https://iclr.cc/Conferences/2025/ReviewerGuide)
- Reviewers judge whether the submission is "clear, technically correct, experimentally rigorous, reproducible" and whether "results, whether theoretical or empirical, are correct and if they are scientifically rigorous".
- The guide's sample reviews include comments such as: "Why so few runs in MC, none of the results presented are significant?" "Most of the results in the paper are not statistically significant." On a figure: "Can you provide some context to understand the significance of this difference?" Elsewhere the paper is called "imprecise and unpolished", and the reviewer objects that "the step-size is set equal for all methods—this is not a valid comparison."

### Inferences
- The NeurIPS item 7 text works as a ready-made spec for figure captions that show error bars. The caption (or the text) should state the statistic (sd, se or CI), the n, the source of variation (seeds, splits, bootstrap), and the method. For bounded metrics such as accuracy or error rates near 0 or 1, use asymmetric intervals (e.g., bootstrap percentile or Wilson) so bars do not leave [0,1].
- Type 3 fonts in figures (commonly from matplotlib without `pdf.fonttype: 42`, xfig, or bitmap fonts) are a known cause of PDFs being sent back at NeurIPS and IEEE.

### Gaps
- ICML 2025 and 2026 author-instruction pages: the PaperGuidelines page returned only navigation. I did not verify whether ICML 2025 and 2026 have a checklist equivalent to NeurIPS item 7, or whether they repeat the Type 1 font rule. (As far as I know ICML uses an Impact Statement, not a full checklist, but this is unverified.)
- ICLR author guide: I did not verify any ICLR rule on fonts or error bars. ICLR encourages a reproducibility statement, but I did not confirm the 2025/2026 wording.
- I did not confirm whether the ICML accessibility page exists for 2025 or 2026; the 2024 page is the one cited.

## Q3. Nature / Springer Nature artwork bar, and IEEE/ACM font embedding

### Takeaway
A "Nature-style" figure uses sans-serif type (Helvetica or Arial) at 5–7 pt, 8-pt bold lowercase panel labels, vector artwork (PDF or EPS) with embedded Type 2/42 fonts, at least 300 dpi for photographs, an accessible color palette, and no colored text. IEEE requires every font, including base fonts, to be embedded and subsetted, and rejects Type 3 bitmap fonts.

### Cited Findings
**Nature Research Figure Guide, "Preparing figures – our specifications"** — [research-figure-guide.nature.com](https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/)
- "All text should be a sans-serif typeface, preferably Helvetica or Arial." "Use Symbol font for glyphs and the Greek alphabet."
- "Embed fonts (True Type 2 or 42)".
- "Minimum text size: 5 pt"; "Maximum text size for all other text is 7-pt".
- Panel labels: "labelled with 8-pt bold, upright (not italic) and lowercase a, b, c, etc."
- Formats: ".pdf or .eps preferred"; "All text, scale bars, boxes, etc. as vector artwork".
- Resolution: "All photographic images must be supplied at a minimum of 300 dpi." The Exporting section of the same page says "For images, minimum 450 dpi", so the page contradicts itself.
- Color: "We recommend supplying your artwork in the RGB colour spectrum." The guide asks for "An accessible colour palette to be used", citing Wong (2011) as an example. Pie charts should use "Solid colours used to differentiate sectors". Avoid "Coloured text; keylines, keys, etc. should be used instead".
- Image integrity is on a separate linked page that I did not fetch.
- The main final-submission page (https://www.nature.com/nature/for-authors/final-submission) redirects to a login and could not be fetched.

**IEEE / font embedding**
- IEEE Author Center: use IEEE PDF eXpress to check that the paper meets IEEE Xplore requirements — [Meet IEEE Xplore Requirements](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/meet-ieee-xplore-requirements/).
- The IEEE Author PDF Guide says all fonts, including the standard (base) fonts, must be embedded and subsetted. Failure to embed and subset fonts is described as the biggest obstacle to IEEE Xplore compliance — [IEEE Author PDF Guide V32](https://ewh.ieee.org/conf/aeect/2013/pdf/Author-PDF-Guide-V32.pdf) (search summary).
- IEEE graphics guidance: if you supply EPS, PS or PDF files, either convert all text to outlines or embed the fonts — [IEEE journal graphics file formatting](https://journals.ieeeauthorcenter.ieee.org/create-your-ieee-journal-article/create-graphics-for-your-article/file-formatting/) (search summary).
- Why Type 3 is rejected: bitmap fonts are device-specific and do not render well both on screen and in print. Type 3 fonts usually come from embedded figures — [UCI "Use Type-1 Fonts in PDF Papers"](https://ics.uci.edu/~chenli/pdf-font-types/); [ras.papercept support](https://ras.papercept.net/conferences/support/general.php) (search summary).

### Inferences
- Nature's 5–7 pt is the size at final printed width (89 mm single column, 183 mm double column, from my own knowledge; not verified on the fetched page). ML venues ask for roughly body-text size: ACL says use the document font size, and ICML says no smaller than the caption. So "Nature-style" in an ML paper should mean the clean styling (sans-serif, lowercase bold panel labels, vector output, restrained palette), not Nature's small text sizes.

### Gaps
- I did not verify Nature's column widths in mm, its line-width minimums, or its image-integrity policy text.
- I did not fetch ACM's TAPS font rules; ACM uses its own templates and the TAPS system.

## Q4. Alt text for charts and diagrams, and how to add it in LaTeX

### Takeaway
SIGACCESS's "Describing Figures" guide is the standard reference that ICML and UIST point to. For a chart, give the title, the axes and the key trend, plus the data or a link to it for complex charts. For a diagram, give the type, the number of elements, the connectors, the shape and the start and end points, then the details. Do not repeat the caption. In LaTeX, the Tagging Project now supports `\includegraphics[alt={...}]` for tagged PDFs: TeX Live 2025, with the November 2025 LaTeX release for full support.

### Cited Findings
**SIGACCESS "Describing Figures"** — [sigaccess.org](https://www.sigaccess.org/welcome-to-sigaccess/resources/describing-figures/)
- Charts: "give a brief description including the title and axis labels" and mention trends that are not already in the text. For simple charts, state the data points. For complex charts, "provide an appendix or a separate document containing the data in a table". For scatterplots, describe where points concentrate and how that changes.
- Diagrams and flowcharts: start by "identifying the type of diagram, number of elements, type of connectors", the overall shape and the start and end points, then give details. Present complex figures as lists or nested lists.
- General: "Keep the description as short as possible". The first sentence should be a title of 125 characters or fewer. Go from general to specific, do not repeat the text, spell out abbreviations, and mention color only when it matters. Long descriptions go in an appendix "if possible, or a separate document".
- ICML 2024 adds: highlight what is salient to the paper, not what the caption already says — [ICML 2024 accessibility](https://icml.cc/Conferences/2024/AccessiblePapersAndTalks).
- DIS 2023 (ACM): alt text in papers can be longer and more technical than social-media alt text, because readers are researchers — [DIS 2023 Creating Accessible Figures and Tables](https://dis.acm.org/2023/creating-accessible-figures-and-tables/) (search summary).
- UIST 2026 requires alt text for all figures, subfigures and tables and refers authors to SIGACCESS — [UIST 2026 accessibility](https://uist.acm.org/2026/accessibility/) (search summary).
- SIGCHI: use shapes and patterns, not color alone — [SIGCHI Accessibility Guide for Authors](https://sigchi.org/resources/guides-for-authors/accessibility/) (search summary).

**LaTeX mechanics**
- LaTeX Tagging Project usage example: `\includegraphics[height=4cm,alt={Portrait of Shakespeare}]{william-shakespeare.jpg}` — [tagging-project.latex-project.org usage instructions](https://tagging-project.latex-project.org/documentation/usage-instructions) (search summary).
- `graphicx` in TeX Live 2025 accepts `alt` directly. Purely decorative images should use the `artifact` key. The `alt` key also works for `tikzpicture` and `picture`, although tikz support is only partial — [latex-lab-graphic docs (CTAN)](https://ctan.csail.mit.edu/macros/latex-dev/required/latex-lab/latex-lab-graphic.pdf); [TUG MacTeX tagging page](https://tug.org/mactex/taggingproject.html) (search summary).
- One workshop deck says full tagging "Requires the November 2025 release of LaTeX (or later)". Tagging is enabled with `\DocumentMetadata{tagging=on, ...}` before `\documentclass`, from my own knowledge of the project's usage docs and not directly fetched — [TAMU tutorial](https://esail.tamu.edu/faculty-tutorials/accessible-latex-pdf-ua-2-overleaf-2025/); [Overleaf: creating accessible PDFs](https://docs.overleaf.com/writing-and-editing/creating-accessible-pdfs) (search summary).
- Caveat: the Tagging Project and LaTeXML work only with some packages and classes; others may fail to compile or give poor accessibility. The project keeps a status page of compatible packages — [Utah: Accessible LaTeX Generated PDFs](https://www.math.utah.edu/accessibility/latex-generated-pdfs.php) (search summary).

### Inferences
- Venue style files such as acl.sty and neurips_20xx.sty may not be tagging-compatible. A practical fallback is to write alt text in an appendix ("Figure descriptions"), as SIGACCESS allows, or to use the older `pdfcomment` `\pdftooltip` or `accsupp` approaches. Test these with the venue's class before relying on them.

### Gaps
- I did not fetch documentation for `pdfcomment`/`\pdftooltip` or `accsupp` usage, Chartability (Frank Elavsky), or the W3C WAI "Complex Images" tutorial. They are standard references but are not verified in these notes.
- I did not confirm whether ACL's current style file supports `\DocumentMetadata` tagging.

## Q5. Common reviewer complaints and pitfalls with figures in ML/NLP papers

### Takeaway
Official reviewer guides list clarity, rigor and significance as review criteria but say almost nothing about figures. The figure-specific complaints come from sample reviews, venue checklists and researcher advice. The recurring ones are: no error bars or significance, too few runs, unfair comparisons, figures that cannot be read in isolation (no self-contained caption, no units or axis labels), text too small at print size, reliance on color alone, raster or JPEG artifacts, and figures not referenced in the text. Lipton and Steinhardt add a deeper problem: failure to identify where empirical gains come from (missing ablations).

### Cited Findings
- No significance or too few runs: sample ICLR reviews ask "Why so few runs in MC, none of the results presented are significant?" — [ICLR 2025 Reviewer Guide](https://iclr.cc/Conferences/2025/ReviewerGuide). NeurIPS item 7 and ARR C3 encode the same complaint (see Q1 and Q2).
- Unfair comparisons and missing context for differences shown in a figure: "the step-size is set equal for all methods—this is not a valid comparison"; "Can you provide some context to understand the significance of this difference?" — [ICLR 2025 Reviewer Guide](https://iclr.cc/Conferences/2025/ReviewerGuide).
- Lipton and Steinhardt, "Troubling Trends in Machine Learning Scholarship" (2018) name four trends: "failure to distinguish between explanation and speculation", "failure to identify the sources of empirical gains", "mathiness: the use of mathematics that obfuscates or impresses rather than clarifies", and "misuse of language" — [arXiv 1807.03341](https://arxiv.org/abs/1807.03341).
- Jason Eisner (thesis-writing advice): figures and tables "should be clearly structured in the first place". Graphs "should have labeled axes with units". A caption should explain how to read the figure and what conclusions to draw. The text should refer readers to each figure, and captions can point to related sections and figures. Use `\caption[short]{long}` so the list of figures gets a short title — [Eisner, How to write a thesis](https://www.cs.jhu.edu/~jason/advice/how-to-write-a-thesis.html).
- Jia-Bin Huang: include an overview figure in which "Label everything so that it provides a clear roadmap of the entire paper". Use teasers to "Show off the strongest results (Input and Output)". Use "self-contained" captions, because "It's annoying to dig into the texts and match them to the figures". Avoid JPEG and use PNG or PDF; avoid low-resolution images — [Huang thread "How to write a paper that looks like a good one?"](https://threadreaderapp.com/thread/1437443017510621185.html); [Huang LaTeX tips slides (via gangw.web.illinois.edu)](https://gangw.web.illinois.edu/latex.pdf) (search summary).
- Check figures in the compiled PDF at actual size, because small text becomes unreadable once a figure is scaled to column width — [guanyingc latex_paper_writing_tips](https://www.Github.com/guanyingc/latex_paper_writing_tips) (search summary).
- Font size and color abuse: ACL may desk-reject papers that "abuse the font size or spacing for figures/tables". ICML wants figure text no smaller than the caption. ACL, ICML and SIGCHI all say not to rely on color alone — see the Q1 and Q2 sources.
- Figures placed far from their first mention: ACL asks that figures be placed "near where they are first discussed" — [ACLPUB](https://acl-org.github.io/ACLPUB/formatting.html).

### Inferences
- A pre-submission figure checklist that follows from these sources:
  1. Figure text is at least caption size (ICML) or body size (ACL) at final width.
  2. Fonts are vector and embedded (no Type 3).
  3. Every figure is referenced in the text and placed near its first mention.
  4. Captions are self-contained: they say what is plotted, how to read it, and the takeaway, plus n, the statistic, and what the bars mean.
  5. Error bars are asymmetric or bootstrapped for bounded metrics.
  6. The figure does not rely on color alone: use markers and line styles too, and keep colors consistent across figures.
  7. Exact numbers are also given in a table or appendix.
  8. Qualitative examples are selected by a stated rule (random, or the first n) rather than cherry-picked.
  9. Axes are labeled with units, and any non-zero baseline is flagged.
  10. Alt text is provided or an appendix of figure descriptions is included.
- Items 7–9 (numbers backing figures, cherry-picking, truncated axes) are widely repeated advice, but I found no official venue text for them in this session.

### Gaps
- I did not fetch Simon Peyton Jones's "How to write a great research paper", Karpathy's or Sasha Rush's advice, Devi Parikh and Dhruv Batra's writing tips, or Kording and Mensh's "Ten simple rules". No quotes from them are included.
- I found no primary source that measures how often reviewers raise figure complaints. The list above is qualitative.
- "Truncated axes" and "inconsistent colors across figures" are standard visualization advice (Tufte; Rougier et al., "Ten Simple Rules for Better Figures", PLoS Comp Bio 2014), but I did not fetch those sources here.

## Q6. Thesis-specific figure rules

### Takeaway
University rules vary, and I fetched no specific university's rules. The common conventions I could source are: short captions for the List of Figures via `\caption[short]{long}`, and reuse of one's own ACL papers, which is permitted because papers from 2016 onward are CC BY 4.0 (with attribution).

### Cited Findings
- ACL Anthology copyright: "Starting 1 January 2016, all subsequently published ACL conference and workshop publications will be using the Creative Commons Attribution 4.0 International License (CC BY 4.0)." Earlier ACL materials are "Creative Commons 3.0 BY-NC-SA". Third-party proceedings hosted in the Anthology (e.g., COLING, LREC) "retain their original copyrights" — [ACL Anthology copyright FAQ](https://aclanthology.org/faq/copyright).
- arXiv: if you are the copyright holder you do not need arXiv's permission to reuse the full text — [arXiv reuse](https://info.arxiv.org/help/license/reuse.html) (search summary).
- Use `\caption[short version]{long version}` for the list of figures, and refer to every figure in the text — [Eisner](https://www.cs.jhu.edu/~jason/advice/how-to-write-a-thesis.html).
- Some graduate schools now have accessibility requirements for theses, e.g., [University of Utah thesis handbook: accessibility](https://gradschool.utah.edu/thesis/handbook/accessibility.php) (search result only, not fetched).

### Inferences
- Reusing one's own figures from an ACL, EMNLP or NAACL paper published in 2016 or later in a thesis needs only attribution, e.g., "Reproduced from [Author et al., 2025], CC BY 4.0". Papers at other publishers (IEEE, Springer, Elsevier) usually need the publisher's author-reuse terms checked.
- Numbering figures by chapter (Figure 3.2) is the default in LaTeX `report` and `book` classes and in most thesis templates. This is a convention, not something verified for a particular university here.

### Gaps
- I did not fetch the user's own university thesis guidelines; check its graduate-school formatting handbook for figure numbering, list of figures, caption placement and permissions.
- I did not verify NeurIPS or ICML (PMLR) copyright and license terms for reuse in a thesis.
