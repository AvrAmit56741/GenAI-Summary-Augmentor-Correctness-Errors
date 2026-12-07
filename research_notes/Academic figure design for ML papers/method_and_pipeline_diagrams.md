# Method-Overview, Pipeline and Flowchart Figures for Top-Tier NLP/ML Papers

Scope: Figure 1 teaser vs. method overview; visual grammar; example-driven pipelines; failure modes; process and tools (incl. AI diagram generators); fonts and sizes. Written for a LaTeX NLP thesis whose method is a multi-stage pipeline (LLM-based error injection into Hebrew summaries, then classifiers).

Source-access note: Nature Methods "Points of View" columns (Bang Wong et al.) are paywalled. Their content below comes from the Nature blog index, PubMed and search snippets, not the full texts. Devi Parikh, Sasha Rush and Simon Peyton Jones were searched for but **no figure-specific primary source by them was found**, so nothing is attributed to them (see Gaps).

---

## 1. Teaser (Figure 1) vs. method overview: purposes and differences

### Takeaway
The teaser "teases": it shows *what* the paper does and why it matters, usually with one concrete input/output example or before/after contrast. It is deliberately not a summary of the method. The method overview shows *how* the method works: a computation graph at the right level of abstraction that also works as a roadmap to sections and equations. Both need captions that stand alone.

### Cited Findings
- SIGGRAPH research guide: the teaser should help readers "understand what the paper is about" via an explanatory figure, results in context, or an application example. "The goal is not to give an overview of the entire method, but rather to 'tease' the reader." It warns: "Be careful of cherry picking your absolute best result for the teaser." — [SIGGRAPH Research Careers: What are figures for and how do I compose them?](https://research.siggraph.org/blog/guides/what-are-figures-for-and-how-do-i-compose-them)
- Same guide: "Each figure should illustrate a unique point, if possible." Illustration figures should "illustrate a single idea", using toy examples when needed. Test the figure alone and then with its caption. — [SIGGRAPH guide](https://research.siggraph.org/blog/guides/what-are-figures-for-and-how-do-i-compose-them)
- Jia-Bin Huang: show an overview figure of how the method works and "label everything so that it provides a clear roadmap of the entire paper". Also move figures and tables toward the top of the paper. — [Huang thread "How to write a paper that looks like a good one?"](https://threadreaderapp.com/thread/1437443017510621185.html)
- Jia-Bin Huang describes the overview figure as a "centralized hub" that connects the important equations, notations and sections. His LaTeX slides advise: "Visualize the algorithm; Provide forward references to equations and sections." — [Huang thread (2020)](https://threadreaderapp.com/scrolly/1279992087497314305); [Huang, "Research 101: Paper writing with LaTeX" slides](https://www.slideshare.net/slideshow/research-101-paper-writing-with-latex/72377683)
- Bang Wong, "The overview figure" (Nat. Methods 8(5):365, May 2011): illustrative schematics in overview figures make publications accessible to a wider audience and give context to the data. An effective opening figure "constructs a mental model for understanding the technology and primes readers to expect [the] primary data type." Overview figures convey general concepts rather than present data. They should be designed with an economy of marks and kept compact. — [PubMed 21678616](https://pubmed.ncbi.nlm.nih.gov/21678616/); [Nature index of Points of View](https://blogs.nature.com/blog/data-visualization-points-of-view/); [Nature article page (paywalled)](https://www.nature.com/articles/nmeth0511-365)
- Wong (same column, per snippet): "When the numbers of elements do not match from one step to the next, it can confuse readers and compromise the utility of overview figures." — [Nature article page via search snippet](https://www.nature.com/articles/nmeth0511-365)
- Empirical: in a study of computer-vision papers, many teaser images "look surprisingly like advertisements for the paper's contribution", often as side-by-side comparisons. About 99% of papers have a figure, averaging 6 to 7 figures per paper. — [Sam Goree, blog on paper figures](https://samgoree.github.io/2022/09/22/paper_figures.html); [Goree et al., "Attention is All They Need" arXiv 2209.11200](https://arxiv.org/html/2209.11200v3)
- Torralba, Isola and Freeman: "it can be very helpful to show a simple example that captures the main idea of the paper". "The figures and their captions should be self-contained and tell the story of the paper." The caption "should point to what the reader should take away from the figure." Many readers read only the title, and fewer still look at the figures, so figures must work for skimmers. — [Foundations of Computer Vision, ch. "How to Write Papers"](https://visionbook.mit.edu/how_to_write_papers.html)

### Inferences
- **For this thesis, Figure 1 (teaser)** should be one concrete Hebrew source snippet, a faithful summary, and an augmented summary with the injected error highlighted (for example, a swapped entity or a wrong pronoun reference). Add a tag naming the error type and a classifier verdict. That is a before/after contrast, which matches the "results in context" and "explanatory figure" teaser types. Include an English gloss or translation line so reviewers who can't read Hebrew follow it. Keep RTL Hebrew text as text, not images, and check the rendering.
- **The method overview (Figure 2 or in Ch. 3)** should be the computation graph: corpus, then error-type taxonomy, then LLM injection prompt, then validation/filtering, then augmented dataset, then classifier training/eval. Number the stages (1 to N) and reuse those numbers in section headings ("§3.2 Stage 2: Injection").
- Avoid cherry-picking the cleanest injection for the teaser. A typical example, with the caption noting the injected error type, is more honest and in line with the SIGGRAPH advice.

### Gaps
- No figure-specific primary writing found from Devi Parikh, Dhruv Batra, Sasha Rush or Simon Peyton Jones. Peyton Jones's "How to write a great research paper" talk is about writing in general and was not verified for figure advice in this session.

---

## 2. Visual grammar: glyphs, color, arrows, direction, alignment, hierarchy, flowchart standards

### Takeaway
Treat the diagram as a computation graph: nodes are operations, arrows are dependencies. Read it left to right, give each entity type one glyph and one color meaning, use arrows sparingly with one meaning each, align to a grid, keep text consistent, and never encode a critical distinction in color alone.

### Cited Findings
**Jia-Bin Huang, "How to draw an overview figure?" (2023)**, 12 tips — [thread](https://threadreaderapp.com/thread/1665738070002483201.html) (original: [x.com/jbhuang0604/status/1665738070002483201](https://twitter.com/jbhuang0604/status/1665738070002483201))
1. Choose the right level of abstraction, built around a key message.
2. Think in terms of a computational graph: nodes for computations, arrows for dependencies.
3. Use an example: show intermediate variables or data concretely.
4. Follow a left-to-right direction.
5. Use formatting strategically to show similarity, grouping and contrast, but don't overdo it.
6. Use a proper, consistent font size. "Don't make your overview figure a vision test."
7. Use consistent capitalization (pick one of sentence case, title case, all caps, or lowercase).
8. Align everything: positions, spacing, sizes.
9. Use consistent label placement (above, below, within, or right).
10. Provide a roadmap: label sections, equations and figures.
11. Be explicit about dependencies: when arrows merge, show the operation (add, concat, max, ...).
12. Don't overload the interface: a one-input module should not look like it takes two.

**Nature Methods Points of View (Bang Wong and coauthors)** — titles, dates and one-line gists from [Nature's index](https://blogs.nature.com/blog/data-visualization-points-of-view/):
- *Arrows* (Sep 2011, [nmeth.1676](https://www.nature.com/articles/nmeth.1676)): use arrows sparingly and consistently. Per search snippets, Wong counted nearly 300 arrows in a single issue. He says arrows work best for focusing attention on *relationships between elements* rather than the elements themselves. He describes a balanced print arrow as a 0.75 pt stem with the arrowhead scaled to 60%. (Snippet-level, full text paywalled.)
- *Gestalt principles* Parts 1 and 2 (Nov/Dec 2010; [nmeth1110-863](https://www.nature.com/nmeth/journal/v7/n11/full/nmeth1110-863.html), [nmeth1210-941](https://www.nature.com/nmeth/journal/v7/n12/full/nmeth1210-941.html)): use proximity, similarity, enclosure and connection to arrange elements so that grouping carries meaning.
- *Salience* (Oct 2010, [nmeth1010-773](https://www.nature.com/nmeth/journal/v7/n10/full/nmeth1010-773.html)) and *Salience to relevance* (Nov 2011, [nmeth.1762](https://www.nature.com/nmeth/journal/v8/n11/full/nmeth.1762.html)): make the most relevant information the most noticeable.
- *Layout* (Oct 2011, [nmeth.1711](https://www.nature.com/nmeth/journal/v8/n10/full/nmeth.1711.html)): layout should expose the hierarchy of informational elements.
- *Negative space* (Jan 2011, [nmeth0111-5](https://www.nature.com/nmeth/journal/v8/n1/full/nmeth0111-5.html)): whitespace emphasizes content.
- *Pathways* (Jan 2016, [nmeth.3699](https://www.nature.com/nmeth/journal/v13/n1/full/nmeth.3699.html)): visual grouping clarifies information flow in pathway diagrams.
- *Simplify to clarify* (Aug 2011, [nmeth.1660](https://www.nature.com/nmeth/journal/v8/n8/full/nmeth.1660.html)); *Labels and callouts* (Apr 2013, [nmeth.2405](https://www.nature.com/nmeth/journal/v10/n4/full/nmeth.2405.html)): labels need the same consistency and alignment as body text. *Typography* (Apr 2011, [nmeth0411-277](https://www.nature.com/nmeth/journal/v8/n4/full/nmeth0411-277.html)); *Neural circuit diagrams* (Mar 2016, [nmeth.3777](https://www.nature.com/nmeth/journal/v13/n3/full/nmeth.3777.html)): alignment and consistency untangle complex diagrams. *Pencil and paper* (Nov 2012, [nmeth.2223](https://www.nature.com/nmeth/journal/v9/n11/full/nmeth.2223.html)): sketch first. *The design process* (Dec 2011, [nmeth.1783](https://www.nature.com/nmeth/journal/v8/n12/full/nmeth.1783.html)).
- *Color blindness* (Jun 2011, [nmeth.1618](https://www.nature.com/nmeth/journal/v8/n6/full/nmeth.1618.html)); *Avoiding color* (Jul 2011, [nmeth.1642](https://www.nature.com/nmeth/journal/v8/n7/full/nmeth.1642.html)): alternatives to color can improve clarity.
- *Symbol ambiguity* (related column, per search snippet): when the same graphical representation means different things, it "impedes efficient and accurate decoding of information." — via search result on [Nature PoV](https://blogs.nature.com/blog/data-visualization-points-of-view/)

**Color and accessibility**
- ACL formatting rules: color is allowed, but figures "should not rely on color alone to show critical distinctions", and grayscale readability is strongly encouraged. — [ACL paper formatting guidelines](https://acl-org.github.io/ACLPUB/formatting.html)
- Okabe and Ito (Color Universal Design): don't rely on color alone; add shape, line style or hatching. Label directly rather than through a color key. Use vermilion instead of pure red, reddish purple instead of violet, bluish green for green. When two colors are both warm or both cool, separate them by brightness or saturation. — [Okabe and Ito, "Color Universal Design"](https://jfly.uni-koeln.de/color/)

**Style norms observed in NeurIPS method diagrams (PaperBanana)**
- The style guide PaperBanana distilled from NeurIPS 2025 methodology diagrams says to "use color to group logic, not just to decorate" and to avoid fully saturated backgrounds. Process nodes are rounded rectangles, and cylinders are reserved for databases, buffers and memory. Solid borders mark physical components, dashed borders mark logical stages. Text is sans-serif, with serif italic for math variables. The named prevailing aesthetic is "Soft Tech & Scientific Pastels." Its readability criterion includes few crossing lines. — [PaperBanana, arXiv 2601.23265](https://arxiv.org/html/2601.23265v1)

**Flowchart standards**
- ISO 5807:1985 defines documentation symbols and conventions for data, program and system flowcharts (process rectangle, decision diamond, data parallelogram, stored-data symbols, and so on). — [ISO 5807:1985](https://www.iso.org/standard/11955.html)

### Inferences
- **Glyph legend for this thesis** (pick once, reuse in every figure, define in the first figure's caption or a small legend):
  - data/document: page or document shape, or rectangle with text sample
  - dataset/collection: cylinder (matches the PaperBanana norm)
  - LLM call: rounded rectangle in one accent color plus a small chat/LLM icon
  - deterministic code/filter: plain rounded rectangle
  - human annotation step: person icon or a distinct (for example, dashed) border
  - classifier/model being trained: one shape and color
- **Arrows:** solid for data flow. Dashed for "used for training / supervision" or optional feedback, but only if needed, and stated in the legend. One arrowhead style throughout (TikZ `-{Stealth}` or `-{Latex}`). Where streams merge (for example, source + summary + error type into the injection prompt), label the merge ("prompt template") per Huang tip 11.
- **Color meaning:** at most 3 to 4 semantic hues (for example: original/faithful = blue, injected error = vermilion, LLM components = one neutral accent, classifier = green), from the Okabe–Ito set. Pair the error highlight with an underline or strike-through, so it survives grayscale per ACL.
- **ISO 5807 flowcharts:** ML papers generally do not use these symbols (inference from PaperBanana's style survey, which describes rounded-rectangle and cylinder conventions rather than ISO symbols). Use a decision diamond only where there is a real branch, such as an "LLM validator: error present? yes/no then discard" step. Readers recognise it, but full ISO compliance is unnecessary.
- **Hebrew/RTL caveat:** figures read left to right (Huang tip 4), while the Hebrew text inside boxes reads right to left. Keep the pipeline flowing left to right and right-align Hebrew text blocks inside nodes. Don't mirror the whole diagram.

### Gaps
- The full texts of the Nature Methods "Arrows" and "Pathways" columns couldn't be fetched (paywall). The 0.75 pt / 60% numbers come from a search snippet. If quoted in the thesis, verify them from a library copy.
- No source found that empirically compares ISO flowchart symbols with ad-hoc ML diagram styles for comprehension.

---

## 3. Example-driven pipelines and how famous papers did it

### Takeaway
The strongest NLP method figures run one concrete example through every stage, so the reader sees actual intermediate artifacts (prompts, outputs, scores) rather than abstract boxes. Numbered steps that match the text are another hallmark.

### Cited Findings
- Huang tip 3: "Use an example". Show intermediate variables or data with a concrete example to make the abstract workflow concrete. — [Huang overview-figure thread](https://threadreaderapp.com/thread/1665738070002483201.html)
- Torralba, Isola and Freeman: show "a simple example that captures the main idea of the paper." — [visionbook ch. 53](https://visionbook.mit.edu/how_to_write_papers.html)
- PaperBanana evaluation dimensions for method diagrams: Faithfulness (match to the method text and caption) and Readability are primary. Conciseness (core information without clutter) and Aesthetics are secondary. — [PaperBanana](https://arxiv.org/html/2601.23265v1)

### Inferences (figure descriptions from the author's familiarity with these papers; not re-verified figure by figure in this session, so check each before citing)
- **Transformer** ([Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)), Fig. 1: an architecture-level diagram with no example. Repeated blocks are shown once with "N×", residual "Add & Norm" is made explicit, and the encoder sits left of the decoder. It shows how to compress repetition and make merge operations explicit (Huang tip 11).
- **BERT** ([Devlin et al. 2019](https://arxiv.org/abs/1810.04805)): pretraining and fine-tuning are shown side by side with the same visual vocabulary, and example token sequences sit under the model ([CLS], [SEP], masked tokens). A separate figure shows input embeddings as the sum of token, segment and position embeddings, with a concrete sentence.
- **Chain-of-Thought** ([Wei et al. 2022](https://arxiv.org/abs/2201.11903)), Fig. 1: a pure before/after teaser. Standard prompting and CoT prompting sit side by side on the same math word problem, the reasoning is highlighted, and the answers are marked wrong vs. right. This is the closest template for an error-injection teaser.
- **InstructGPT/RLHF** ([Ouyang et al. 2022](https://arxiv.org/abs/2203.02155)), Fig. 2: three columns labelled Step 1/2/3 (SFT, reward model, PPO). Each step runs the same concrete prompt ("Explain the moon landing to a 6 year old"), human labelers appear as icons, and the step numbering matches the text. This is the canonical multi-stage data pipeline layout, and the closest template for this thesis's method figure.
- **RAG** ([Lewis et al. 2020](https://arxiv.org/abs/2005.11401)), Fig. 1: query encoder, then retriever (MIPS), then generator, with example queries for several tasks, and a note on which parts get gradients during end-to-end training.
- **Toolformer** ([Schick et al. 2023](https://arxiv.org/abs/2302.04761)): the teaser shows example text with inline API calls and their results, and the method figure shows sample, execute and filter steps on one example. That sample-execute-filter pattern is directly analogous to generate-inject-validate.
- **FActScore** ([Min et al. 2023](https://arxiv.org/abs/2305.14251)), Fig. 1: a generated biography is split into atomic facts, each marked supported or unsupported, giving a score. The example IS the method.
- **QAGS** ([Wang et al. 2020](https://arxiv.org/abs/2004.04228)): summary, then generated questions, then answers from source vs. summary, then compare. A concrete example runs through every stage.
- **SummaC** ([Laban et al. 2022](https://arxiv.org/abs/2111.09525)): the figure shows the sentence-level NLI pair matrix between document and summary sentences, then aggregation. The intermediate tensor is shown as a small heat-grid, which is a good way to "show shapes" without dimension notation.
- **AlignScore** ([Zha et al. 2023](https://arxiv.org/abs/2305.16739)): many tasks are unified into one alignment function, with grouped inputs feeding a single model. This shows how to depict multi-source training data without clutter.
- **Takeaway for this thesis:** an InstructGPT-style numbered 3- to 5-column layout, with one Hebrew example carried through it (an English gloss in small italic below), in FActScore/CoT style. Show the actual prompt snippet in a speech-bubble-like box, the LLM output with the injected span highlighted, and the validator's yes/no. For classifiers, show the input pair, then the model, then the label/probability, rather than tensor shapes, unless architecture is a contribution.

### Gaps
- No published empirical study was found that measures reader comprehension of example-driven vs. abstract pipeline figures in NLP.

---

## 4. Common failure modes

### Takeaway
The main failures are too much detail (wrong abstraction level), inconsistent arrows, glyphs, capitalization and fonts, tiny text, color-only encodings, mismatched element counts between steps, ambiguous merges or connections, and mismatch with the text. AI-generated diagrams add connection errors and hallucinated content.

### Cited Findings
- Small text: "Don't make your overview figure a vision test." Misalignments distract readers. Merged arrows without an operation are ambiguous. A module drawn with a fake second input misleads. — [Huang thread](https://threadreaderapp.com/thread/1665738070002483201.html)
- Some CV papers pack visualizations so densely that the text is too small for a standard printer (one example page: nine ROC curves and nine pie charts in its top third). — [Goree](https://samgoree.github.io/2022/09/22/paper_figures.html)
- ACL: papers that abuse font size in figures may be desk rejected. Figures should not rely on color alone. Avoid low-resolution or heavily compressed GIF/JPEG. — [ACL formatting](https://acl-org.github.io/ACLPUB/formatting.html)
- Mismatched element counts across steps confuse readers (Wong). Overloaded symbol meanings impede decoding. — [Nature PoV overview figure](https://www.nature.com/articles/nmeth0511-365); [PoV index](https://blogs.nature.com/blog/data-visualization-points-of-view/)
- Wong's "Into the third dimension" column says 3D works for spatial data but rarely for other types. This supports avoiding decorative 3D icons. — [PoV index](https://blogs.nature.com/blog/data-visualization-points-of-view/) ([nmeth.2151](https://www.nature.com/nmeth/journal/v9/n9/full/nmeth.2151.html))
- Avoid abbreviations and ambiguous labels. — [SIGGRAPH guide](https://research.siggraph.org/blog/guides/what-are-figures-for-and-how-do-i-compose-them)
- In AI-generated method diagrams, the dominant errors are connection errors: redundant connections, mismatched source/target nodes, wrong arrow directions. The critic agent often fails to catch them. — [PaperBanana](https://arxiv.org/html/2601.23265v1)

### Inferences
- A pre-submission checklist built from these:
  1. Does the figure make one point?
  2. Is every glyph and color used with one meaning?
  3. Are merges labelled?
  4. Do stage numbers and names match section titles and text verbatim?
  5. Is text at 7 pt or more when printed at final size?
  6. Does it survive grayscale (print it or desaturate it)?
  7. Does the caption stand alone with a takeaway?
  8. Do element counts stay consistent across steps (for example, one summary in, one augmented summary out per error type)?
  9. Are there no 3D or clip-art icons?
  10. Is it vector with embedded fonts?

---

## 5. Process and tools

### Takeaway
Sketch on paper first, fix the width to the column or text width, then build in a vector tool. TikZ gives perfect font matching and version control but is slow to iterate. draw.io, Inkscape and Figma are faster but need care with fonts and PDF export. AI generators (PaperBanana, AutoFigure, DeTikZify) are useful for drafts and ideation, but their output needs human checking for wrong connections and hallucinations, and is often raster.

### Cited Findings
**Process**
- Sketch with pencil and paper first. — [Nature PoV "Pencil and paper"](https://www.nature.com/nmeth/journal/v9/n11/full/nmeth.2223.html) (via [index](https://blogs.nature.com/blog/data-visualization-points-of-view/))
- Set the artboard width to the column or text width and don't change it afterward. Use vector formats so figures "scale with the resolution at which it is viewed." — [SIGGRAPH guide](https://research.siggraph.org/blog/guides/what-are-figures-for-and-how-do-i-compose-them)
- Wong prefers Adobe Illustrator for drawing arrows (search snippet). — [Nature PoV Arrows](https://www.nature.com/articles/nmeth.1676)

**draw.io / diagrams.net**
- PDF export has a *Crop* option that trims pages to the diagram, and *Include a copy of my diagram*, which embeds editable diagram data in the PDF so it can be reopened in draw.io. Server-side export can't access custom local fonts. The docs advise printing to PDF instead, which also keeps data local. — [draw.io: Export to PDF](https://www.drawio.com/doc/faq/export-to-pdf)
- LaTeX math: enable *Extras > Mathematical Typesetting* and use `$$…$$` or `\(…\)`. Math renders as SVG, and PDF export adds the source as invisible searchable text. Possible extra-whitespace and SVG-text issues are documented. — [draw.io: Math typesetting](https://www.drawio.com/doc/faq/math-typesetting)

**AI diagram tools (2024–2026)**
- **AutomaTikZ** (ICLR 2024): text-to-TikZ, arguing TikZ is a good intermediate representation because vector output is preferred. — [ICLR 2024](https://www.iclr.cc/virtual/2024/poster/17553)
- **DeTikZify** (NeurIPS 2024): turns sketches or existing figures into TikZ programs. Trained on DaTikZv2 (over 360k human-made TikZ graphics), it uses MCTS refinement and reportedly beats GPT-4V and Claude 3 at TikZ synthesis. — [arXiv 2405.15306](https://arxiv.org/abs/2405.15306v3)
- **TikZero** (2025): zero-shot text-to-TikZ that uses images as an intermediary, with DaTikZv3 (over 450k programs). It reportedly matches or exceeds GPT-4o on its benchmarks. — [arXiv 2503.11509](https://pdf.arxiv.org/pdf/2503.11509)
- **PaperBanana** (Google/PKU, ICML 2026): five agents (Retriever, Planner, Stylist, Visualizer, Critic) on Nano-Banana-Pro, with a benchmark of 292 NeurIPS 2025 methodology diagrams. In blind human comparison it won/tied/lost 72.7/20.7/6.6% vs. vanilla Nano-Banana-Pro. Caveats: **raster output that is hard to edit**, a faithfulness gap vs. human references, connection errors the critic misses, and a "visual hallucination" risk that needs human oversight. — [arXiv 2601.23265](https://arxiv.org/html/2601.23265v1); [Google Research](https://research.google/pubs/paperbanana-automating-academic-illustration-for-ai-scientists/)
- **AutoFigure** (Westlake, ICLR 2026): FigureBench has 3,300 text–figure pairs. Generation runs in two stages (semantic parsing and layout, then aesthetic rendering and text refinement). Up to 66.7% of outputs were judged publication-ready by experts. A separate AutoFigure-Edit offers editable icons and text. — [arXiv 2602.03828](https://arxiv.org/abs/2602.03828); [GitHub](https://github.com/lartpang/AutoFigure)

### Inferences (tool trade-offs; general knowledge, not individually sourced this session)
- **TikZ** (with `positioning`, `fit`, `arrows.meta`, `backgrounds`, `calc`, `shapes.geometric`, `matrix`; see the [PGF/TikZ manual on CTAN](https://ctan.org/pkg/pgf)):
  - Pros: fonts identical to the body (Times for ACL), exact math, plain-text diffs in git, and named styles (`llm/.style=…`) that enforce one glyph per entity type.
  - Cons: slow visual iteration.
  - Hebrew: needs a XeLaTeX/LuaLaTeX setup (polyglossia/babel with bidi), which can conflict with the ACL pdfLaTeX template. Test early.
  - Use `\tikzexternalize` or `standalone` to compile figures separately.
- **draw.io:** fast, free, and the editable XML (`.drawio`) is versionable. Export PDF with Crop and set the font to Times New Roman / Nimbus Roman to match ACL. Hebrew RTL generally renders, but check the embedded fonts in the PDF (`pdffonts fig.pdf`).
- **Inkscape:** free vector editor with full font control and a PDF+LaTeX export that lets LaTeX typeset the labels.
- **Figma:** best for polish and components (reusable glyphs). PDF export outlines or embeds fonts depending on settings. Not text-diffable.
- **PowerPoint/Keynote:** fast to sketch, and *Save as PDF* plus `pdfcrop` gives vector output. Fonts often mismatch the paper and alignment is coarse.
- **Excalidraw:** hand-drawn look, good for early sketches but too informal for final figures.
- **Mermaid/Graphviz:** auto-layout is good for checking topology or for appendix flowcharts. Their layouts rarely look publication-grade for Figure 1.
- **AI tools:** use them to generate layout options from the method section, then redraw in TikZ or draw.io. Never submit raster AI output without verifying every arrow against the text (PaperBanana's own error analysis).

### Gaps
- No primary source fetched on Figma/Inkscape/Keynote font embedding specifics. The TikZ library list comes from general knowledge of the PGF manual, not a re-fetch.
- No independent (non-author) evaluation found of PaperBanana or AutoFigure for NLP (vs. CV) methodology figures, or for non-English (RTL) text.

---

## 6. Fonts, sizes and widths

### Takeaway
Match the paper's font, keep figure text at 7–9 pt at final printed size (ACL asks for close to the 11 pt body where possible), never below 6 pt. Draw at final width: one column (7.7 cm in ACL) or full text width. Embed all fonts.

### Cited Findings
- SIGGRAPH: "size 8pt is a good default size, 7pt for sub-labels, nothing below 6pt". Match the paper font (e.g., Computer/Latin Modern, Linux Libertine). Keep the artboard at column or text width. — [SIGGRAPH guide](https://research.siggraph.org/blog/guides/what-are-figures-for-and-how-do-i-compose-them)
- ACL:
  - Figure text should match the document text size (11 pt) where possible and be readable on printed A4. Font-size abuse may lead to desk rejection.
  - Fonts must be fully embedded, including in PDF graphics.
  - Columns are 7.7 cm wide with a 0.6 cm gap.
  - Figures are at least one column wide (no text wrapping) and may span both.
  - Captions go below, in 10 pt.
  - Prefer vector PDF/EPS.
  — [ACL formatting guidelines](https://acl-org.github.io/ACLPUB/formatting.html)
- Huang: consistent, clearly visible font size and consistent capitalization. — [Huang thread](https://threadreaderapp.com/thread/1665738070002483201.html)

### Inferences
- The ACL "match 11 pt" rule and the SIGGRAPH "8 pt default" rule conflict slightly. For an ACL-format thesis or paper, aim for 9–10 pt for main labels and 7–8 pt for secondary labels, at final size.
- For a thesis (single column, roughly 15–16 cm text width), a full-width pipeline figure can hold about 4–6 stages left to right with readable text. Beyond that, wrap into two rows or split into an overview figure plus per-stage figures.
- The simplest way to guarantee matching is to draw at final size in TikZ, or in draw.io at the exact cm width with fonts set to the thesis font, then include with `\includegraphics[width=\linewidth]` without rescaling.
