# Production of publication-quality matplotlib figures for LaTeX (ACL paper + XeLaTeX thesis), including Hebrew/RTL text

Research date: 2026-12-08. Package versions were checked on PyPI and GitHub that day: matplotlib 3.11.2 (2026-09-11), tueplots 0.2.6 (2026-11-02), SciencePlots 2.2.2 (2026-06-23), python-bidi 0.6.12 (2026-10-20), mplcairo 0.6.1 (2024-11-11), tikzplotlib 0.10.1 (2022-01-31, the last release). The PyPI JSON endpoints used were https://pypi.org/pypi/<name>/json.

Local check on the user's machine: `~/.cache/morphevalheb_env` has matplotlib 3.11.2. `xelatex` and `pdffonts` are NOT on PATH, so MacTeX/poppler must be installed before the PGF route or font checks will work.

---

## 1. Sizing: getting exact widths and creating figures at final size

### Takeaway
Read `\columnwidth` and `\textwidth` from LaTeX in points (pt) and divide by 72.27 to get inches. Create each figure at exactly that width with a golden-ratio or other fixed height, then include it in LaTeX with `width=\linewidth` or with no scaling at all. For ACL the column width is 7.7 cm (≈219.1 pt, 3.03 in) and the text width is 16.0 cm (≈455.2 pt, 6.30 in) on A4. tueplots has **no ACL bundle**, so build an ACL preset by hand.

### Cited Findings
- Put `\showthe\textwidth` (or `\showthe\columnwidth` in a two-column document) in the .tex file. The compiler halts and prints the width in pt; if it doesn't halt, look in the .log. Multiply pt by 1/72.27 to get inches. The source's `set_size(width_pt, fraction, subplots)` helper sets height = width × golden ratio (√5−1)/2 × rows/cols. — [jwalton.info, "Plot publication-quality figures with matplotlib and LaTeX"](https://jwalton.info/Embed-Publication-Matplotlib-Latex/)
- tueplots uses the same constants: `_POINTS_PER_INCH = 72.27`, `_GOLDEN_RATIO = (5**0.5 - 1)/2`, and a default `pad_inches` of 0.015. Some widths come "via '\showthe\textwidth' in latex". — [tueplots/figsizes.py](https://raw.githubusercontent.com/pnkraemer/tueplots/main/tueplots/figsizes.py)
- ACL official dimensions: "All papers must use A4 paper format (21 cm x 29.7 cm)". Left, right, top and bottom margins are 2.5 cm. "Column width: 7.7 cm", "Column height: 24.7 cm", "Gap between columns: 0.6 cm". Wide figures may run across both columns. — [acl-org/acl-style-files formatting.md](https://github.com/acl-org/acl-style-files/blob/master/formatting.md)
- acl.sty enforces these values with `\PassOptionsToPackage{a4paper,margin=2.5cm,heightrounded=true}{geometry}` and `\setlength\columnsep{0.6cm}` plus `\twocolumn`. — [acl.sty](https://raw.githubusercontent.com/acl-org/acl-style-files/master/acl.sty)
  - Derived (arithmetic): textwidth = 21 − 2×2.5 = 16.0 cm = 6.299 in = 455.24 pt; columnwidth = (16.0 − 0.6)/2 = 7.7 cm = 3.031 in = 219.08 pt. Confirm with `\showthe\columnwidth` in the real document.
- ACL font sizes: document text 11 pt, captions 10 pt, footnotes 9 pt, title 15 pt. All text "should be set in Times Roman" (or Times New Roman or Computer Modern Roman), except non-Latin scripts and math. Captions go below figures, in 10 pt roman. Color is allowed, but figures "should not rely solely on color". — [ACL formatting.md](https://github.com/acl-org/acl-style-files/blob/master/formatting.md)
- tueplots base widths: ICML 2022/2024 half 3.25 in, full 6.75 in; AISTATS same; AAAI 2024 half 3.3 in, full 6.975 in; CVPR 2024 half 3.25 in, full 6.875 in; NeurIPS 2021–2024 and ICLR 2023/2024 single column **5.5 in**; TMLR 6.5 in; JMLR 6.0 in; ECCV 4.8 in (122 mm); a COLM 2026 bundle also exists. — [tueplots/figsizes.py](https://raw.githubusercontent.com/pnkraemer/tueplots/main/tueplots/figsizes.py), [tueplots/bundles.py](https://raw.githubusercontent.com/pnkraemer/tueplots/main/tueplots/bundles.py)
- tueplots bundle functions: cvpr2024, icml2022, icml2024, aistats2022/2023/2025, aaai2024, uai2023, eccv2024, jmlr2001, tufte_book, tmlr2023, neurips2021–2024, iclr2023/2024, colm2026, probnum2025, tue_ai_thesis, plus beamer presets. **There is no ACL/EMNLP/NAACL bundle.** — [tueplots/bundles.py](https://raw.githubusercontent.com/pnkraemer/tueplots/main/tueplots/bundles.py)
- tueplots usage pattern: `plt.rcParams.update(figsizes.aistats2025_half() | fontsizes.aistats2025())`. Settings can be global via `rcParams.update()` or local via `rc_context()`. — [tueplots figsizes.py docstring](https://raw.githubusercontent.com/pnkraemer/tueplots/main/tueplots/figsizes.py), [tueplots README](https://github.com/pnkraemer/tueplots)
- tueplots figsize presets use `constrained_layout=True` and `tight_layout=False` by default. — [tueplots/figsizes.py](https://raw.githubusercontent.com/pnkraemer/tueplots/main/tueplots/figsizes.py)
- Layout engines. Constrained layout "is similar to Tight layout, but is substantially more flexible": it handles colorbars over several Axes, subfigures, and spanning axes, and aligns spines. "Calling tight_layout will turn off constrained layout!" It must be activated before Axes are added, via `plt.subplots(layout="constrained")` or `rcParams['figure.constrained_layout.use']=True`. Default `w_pad`/`h_pad` is 3/72 in (3 pt). It "only considers ticklabels, axis labels, titles, and legends", so other artists may be clipped. — [matplotlib Constrained layout guide](https://matplotlib.org/stable/users/explain/axes/constrainedlayout_guide.html)
- `bbox_inches='tight'` is commonly recommended to strip whitespace. — [jwalton.info](https://jwalton.info/Embed-Publication-Matplotlib-Latex/). Matplotlib has open or closed bug reports on its interactions with `pad_inches` and clipping, for example [#8473](https://github.com/matplotlib/matplotlib/issues/8473) and [#29224](https://github.com/matplotlib/matplotlib/issues/29224).

### Inferences
- Why final size matters: LaTeX scales the whole PDF when `width=` differs from the native width, so a 10 pt tick label in a figure scaled to 60% prints at 6 pt. Font sizes set in matplotlib only hold if the figure is included at its native width. A common practice is `\includegraphics{fig.pdf}` with no width argument, or `width=\columnwidth` when the figure was made at exactly `\columnwidth`.
- `bbox_inches='tight'` changes the saved size: it crops, or expands for out-of-bounds artists, so the PDF is no longer exactly 3.03 in wide. LaTeX `width=\linewidth` then rescales it slightly and fonts drift. The safer route is constrained layout plus a plain `savefig()` without `bbox_inches='tight'`. The output then has exactly the figsize. My local test showed a title clipped at the top when no layout engine was used, which illustrates why one of the two is needed.
- Copy-paste ACL preset (derived, not from a package):
```python
PT = 1/72.27
ACL_COL_IN  = 219.08*PT   # 7.7 cm  -> 3.031 in
ACL_TEXT_IN = 455.24*PT   # 16.0 cm -> 6.299 in
GOLD = (5**.5-1)/2
def acl_size(full=False, frac=1.0, ratio=GOLD, nrows=1, ncols=1):
    w = (ACL_TEXT_IN if full else ACL_COL_IN)*frac
    return (w, w*ratio*nrows/ncols)
fig, ax = plt.subplots(figsize=acl_size(), layout="constrained")
fig.savefig("fig.pdf")  # no bbox_inches='tight' -> exact width
```
- Thesis: take the width from `\showthe\textwidth` in the thesis class/geometry. It depends on the thesis's margins and cannot be assumed.

### Gaps
- I did not verify the exact pt value of `\columnwidth` from a compiled ACL document. The 219.08 pt value is computed from the 7.7 cm spec, and `heightrounded` affects only height.
- NeurIPS/ICLR 5.5 in comes from tueplots' code. I did not cross-check it against neurips_2025.sty.

---

## 2. Fonts: matching the document, usetex vs mathtext vs PGF, Type 3 vs TrueType (42)

### Takeaway
For the ACL paper (pdfLaTeX, Times), use mathtext with `font.family: serif`, `font.serif: Times New Roman` (or STIX), `mathtext.fontset: stix` and `pdf.fonttype: 42`. This needs no TeX at plot time and embeds TrueType fonts. For the XeLaTeX thesis, use the **PGF backend with `pgf.texsystem='xelatex'`** and the thesis's own fontspec and polyglossia preamble, so figure text is typeset by the same engine and font as the body. Check every final PDF with `pdffonts`.

### Cited Findings
- The PGF backend emits pgf/TikZ commands that pdflatex, xelatex or lualatex can process. "XeLaTeX and LuaLaTeX have full Unicode support and can use any font installed on the system". rcParams: `pgf.texsystem` ("xelatex" is the default, or "lualatex"/"pdflatex"), `pgf.rcfonts` (default True, which sets fonts from rcParams via fontspec; set False to configure fonts yourself in `pgf.preamble`), and `pgf.preamble`. — [matplotlib "Text rendering with XeLaTeX/LuaLaTeX via the pgf backend"](https://matplotlib.org/stable/users/explain/text/pgf.html)
- Three ways to use it: `matplotlib.use('pgf')`; `plt.savefig('f.pdf', backend='pgf')`; or `register_backend('pdf', FigureCanvasPgf)` to keep an interactive backend. Example preamble: `\usepackage{unicode-math}`, `\setmainfont{DejaVu Serif}` with `pgf.rcfonts: False`. — [matplotlib pgf docs](https://matplotlib.org/stable/users/explain/text/pgf.html)
- PGF pitfalls from the docs. Matplotlib only auto-escapes `_ ^ %` outside math, so `# & ~ \ { }` need escaping or catcode changes. With XeLaTeX, `\setmathfont{xits-math.otf}` may need the file name rather than the font name. Font mismatch between layout fonts and document fonts shifts text alignment: check the header of the .pgf file. Complex plots can give "TeX capacity exceeded", fixed with `rasterized=True`. PNG output needs pdftocairo or ghostscript. — [matplotlib pgf docs](https://matplotlib.org/stable/users/explain/text/pgf.html)
- Font types in matplotlib: Type 1 (used with usetex, since TeX fonts are usually Type 1); Type 3 ("Full PostScript language, allows embedding arbitrary code", no hinting); TrueType/Type 42 (subsetted via fontTools, supports hinting). "Adobe disabled support for authoring with Type 1 fonts in January 2023." Matplotlib embeds only used glyphs (subsetting). The 14 core PDF fonts can be used without embedding via `pdf.use14corefonts=True`. — [matplotlib "Fonts in Matplotlib"](https://matplotlib.org/stable/users/explain/text/fonts.html)
- Matplotlib 3.11: "Both Type 3 and Type 42 fonts … are now embedded into PDFs without limitation… a corrected Unicode mapping is added for each. This means that all text should now be selectable and copyable". usetex Type 1 fonts are now subsetted instead of fully embedded. — [What's new in Matplotlib 3.11.0](https://matplotlib.org/stable/release/prev_whats_new/whats_new_3.11.0.html)
- Font fallback since 3.6: "Each glyph of the string is rendered using the first font in the list that contains that glyph" (Agg, SVG, PDF, PS). Example: `family=['DejaVu Sans', 'Noto Sans CJK JP']`. — [matplotlib Fonts](https://matplotlib.org/stable/users/explain/text/fonts.html)
- 3.11 adds: missing glyphs fall back to the Unicode "Last Resort" font (`font.enable_last_resort`); fonts are addressable by all SFNT family names; TrueType Collection loading; the `MPL_IGNORE_SYSTEM_FONTS` env var; mathtext `\mathnormal` vs `\mathit`. Warning: if `mathtext.default: it` is set in a matplotlibrc, change it to `normal` or digits render italic. — [What's new 3.11.0](https://matplotlib.org/stable/release/prev_whats_new/whats_new_3.11.0.html)
- ACL requires all fonts to be embedded ("selecting the option of including *all* the fonts"). — [ACL formatting.md](https://github.com/acl-org/acl-style-files/blob/master/formatting.md). aclpubcheck "automatically detects … font errors … margin violations" on camera-ready PDFs. For figures that run into the margin it suggests the adjustbox package. — [aclpubcheck README](https://github.com/acl-org/aclpubcheck)
- Recommended LaTeX-matching rcParams in one blog: `text.usetex: True`, serif, `font.size`/`axes.labelsize` 10 to match a 10 pt document, legend and tick labels 8. — [jwalton.info](https://jwalton.info/Embed-Publication-Matplotlib-Latex/)
- Local verification: on this macOS machine, Times New Roman (all 4 styles), Arial (regular, bold, italic, bold italic) and SF Hebrew contain Hebrew letters (U+05D0) and niqqud (U+05B8). Arial Narrow, Arial Black and Arial Rounded do not. Checked with fontTools on `/System/Library/Fonts/Supplemental/*.ttf`.

### Inferences
- Pragmatic choice per target:
  - **ACL paper (pdfLaTeX + Times):** `font.family: serif`, `font.serif: ["Times New Roman", "STIXGeneral"]`, `mathtext.fontset: stix` (Times-like math), `pdf.fonttype: 42`, `ps.fonttype: 42`. Avoid `text.usetex` unless needed: it is slow, needs TeX on the plotting machine, and gives Type 1 Computer Modern unless you load `times`/`newtx` in `text.latex.preamble`.
  - **XeLaTeX thesis (polyglossia, Times New Roman):** PGF backend, `pgf.texsystem: xelatex`, `pgf.rcfonts: False`, and a `pgf.preamble` that copies the thesis's `\setmainfont{Times New Roman}` plus polyglossia/Hebrew settings. Save as .pdf (compiled by XeLaTeX, so fonts match exactly) or as .pgf `\input` into the thesis (text typeset at thesis-compile time and scales with no font drift, but compilation is slower).
- Font sizes: for ACL, ticks and legend at 8–9 pt and axis labels at 9–10 pt keep figure text at or below the 10 pt caption size. This is a convention, not an ACL rule. I found no ACL rule on minimum figure font size.
- `pdffonts fig.pdf` lists each font's type (Type 1, Type 3, TrueType, CID TrueType) and whether it is embedded and subsetted. Install it with `brew install poppler`.

### Gaps
- I found no first-party ACL statement that Type 3 fonts are rejected. ACL only requires embedding. Publisher rejection of Type 3 is folklore-level here; the matplotlib fonts page does not discuss it either.
- I found no authoritative "7–9 pt minimum" citation in the sources fetched.

---

## 3. File formats, DPI and rasterization

### Takeaway
Use vector PDF for every plot. Rasterize only dense layers (t-SNE or UMAP scatters with thousands of points, pcolormesh, big heatmaps) with `rasterized=True` and `savefig(dpi=300–600)`. Use PNG only for photos or screenshots, and never JPEG for plots.

### Cited Findings
- Prefer vector .pdf or .svg; if raster is unavoidable, choose .png over .jpeg. — [jwalton.info](https://jwalton.info/Embed-Publication-Matplotlib-Latex/)
- "Rasterization is disabled by default." Enable it per artist with `rasterized=True` or `set_rasterized`, or with `Axes.set_rasterization_zorder(z)`, which rasterizes artists with zorder < z (for example `zorder=-10` plus `set_rasterization_zorder(0)`). "The storage size and the resolution of the rasterized artist is determined by its physical size and the value of the dpi parameter passed to savefig." It "only affects vector backends such as PDF, SVG, or PS". The SVG backend ignores dpi; "The PostScript backend does not support transparency". — [matplotlib rasterization demo](https://matplotlib.org/stable/gallery/misc/rasterization_demo.html)
- With PGF, very complex plots give "TeX capacity exceeded"; fix this with `rasterized=True`. — [matplotlib pgf docs](https://matplotlib.org/stable/users/explain/text/pgf.html)

### Inferences
- EPS cannot carry transparency (see the PS note above), so avoid it for figures that use alpha. pdfLaTeX and XeLaTeX both include PDF natively.
- DPI only matters for raster output or rasterized layers. A vector PDF's `dpi=` argument affects only the rasterized parts.

### Gaps
- I did not research PDF/A compliance of matplotlib output (transparency groups); no source fetched.

---

## 4. Style management and consistent colors

### Takeaway
Keep one project `.mplstyle` (or a `figstyle.py` with an rcParams dict) plus one `METHOD_COLORS = {...}` dict imported by every figure script. SciencePlots is fine as a base. tueplots gives venue sizes but lacks ACL.

### Cited Findings
- SciencePlots styles include `science`, `ieee` (single IEEE column, black-and-white friendly), `nature` (sans-serif), `no-latex`, `notebook`, CJK font styles, and color cycles `bright` (colorblind-safe), `high-vis` and `discrete-rainbow-N`. Usage: `import scienceplots` (required since v2.0.0) and then `plt.style.use(['science','ieee'])` or `with plt.style.context('science'):`. The base style "requires Latex" unless combined with `no-latex`. — [SciencePlots README](https://github.com/garrettj403/SciencePlots). Latest release 2.2.2, 2026-06-23 — [PyPI](https://pypi.org/pypi/SciencePlots/json)
- tueplots 0.2.6 (2026-11-02) is actively released. It provides figsizes, fontsizes, fonts and bundles, applied via `rcParams.update` or `rc_context`. — [tueplots GitHub](https://github.com/pnkraemer/tueplots), [PyPI](https://pypi.org/pypi/tueplots/json)
- Style sheets can be saved, for example as `tex.mplstyle`, and loaded with `plt.style.use('tex')`. — [jwalton.info](https://jwalton.info/Embed-Publication-Matplotlib-Latex/)
- Matplotlib 3.11 adds named accessible color sequences: `okabe_ito` (distinguishable under common color-vision deficiencies and in print) and `petroff6`/`petroff8`, alongside `petroff10` from 3.10. The default cycle can be set to a named sequence in matplotlibrc or a style file, for example `cycler(color='okabe_ito')`. — [What's new 3.11.0](https://matplotlib.org/stable/release/prev_whats_new/whats_new_3.11.0.html)

### Inferences
- Suggested `paper.mplstyle` for ACL (synthesized from the sources above):
```
font.family: serif
font.serif: Times New Roman, STIXGeneral
mathtext.fontset: stix
font.size: 9
axes.labelsize: 9
axes.titlesize: 9
xtick.labelsize: 8
ytick.labelsize: 8
legend.fontsize: 8
legend.frameon: False
axes.spines.top: False
axes.spines.right: False
axes.linewidth: 0.6
lines.linewidth: 1.2
xtick.major.width: 0.6
ytick.major.width: 0.6
figure.constrained_layout.use: True
savefig.format: pdf
pdf.fonttype: 42
ps.fonttype: 42
```
- Color consistency: define `METHOD_COLORS = {"GPT-4o": ..., "DictaLM": ..., ...}` once (for example from Okabe-Ito) and always look colors up by method name, never by plotting order. Also vary marker or linestyle, since ACL says not to rely solely on color.

### Gaps
- I did not fetch the seaborn `set_context("paper")` docs. In seaborn, "paper" scales fonts by roughly 0.8 relative to "notebook", but this is unverified here.

---

## 5. Reproducibility and LaTeX inclusion

### Takeaway
Use one script per figure that reads saved results (CSV/JSON) and writes `figures/<name>.pdf`, driven by a Makefile. Never export figures from notebook state. Include figures at native size and use subcaption for panels.

### Cited Findings
- The pattern of generating figures from scripts with fixed rcParams and sizes to match the document is the premise of tueplots ("figure sizes should match the text-width in your publication"). — [tueplots README](https://github.com/pnkraemer/tueplots)
- `PdfPages(..., metadata={'author': ...})` shows that metadata can be attached to PDFs. `savefig(metadata=...)` similarly lets provenance (script name, git hash, data file) be embedded in the PDF Info dict. — [matplotlib pgf docs (PdfPages example)](https://matplotlib.org/stable/users/explain/text/pgf.html)
- For figures overflowing ACL margins, use adjustbox; aclpubcheck flags margin violations. — [aclpubcheck README](https://github.com/acl-org/aclpubcheck)

### Inferences
- Recommended layout: `paper/figures/src/fig_<name>.py` → reads `paper/results/...json` → writes `paper/figures/fig_<name>.pdf`. A Makefile rule has the PDF depend on the script, the data file and `paper.mplstyle`. Embed provenance with `fig.savefig(path, metadata={"Creator": f"{script}@{git_sha}", "Subject": data_path})`. Set `SOURCE_DATE_EPOCH` or `metadata={"CreationDate": None}` for byte-stable PDFs (the matplotlib savefig metadata option exists; byte-stability is not verified here).
- Panels: either one matplotlib figure with in-figure "(a)"/"(b)" labels (`ax.set_title("(a) ...", loc="left")`), or separate PDFs per panel in `\begin{subfigure}{0.48\linewidth}` from the `subcaption` package. Each panel PDF must then be made at 0.48×width, or fonts shrink.

### Gaps
- I did not fetch Overleaf docs on subcaption or snakemake docs; the recommendations above are standard practice, not cited.

---

## 6. Alternatives: pgfplots / tikzplotlib

### Takeaway
tikzplotlib is effectively unmaintained. Its last release, 0.10.1, dates from January 2022. It is not archived, but it breaks on matplotlib ≥ 3.8 because of the removed `common_texification`, and the fix PRs have stayed unmerged since 2024. Don't build on it. The matplotlib PGF backend gives most of the benefit (LaTeX-typeset text, matched fonts) while keeping the plotting in Python.

### Cited Findings
- tikzplotlib on PyPI: latest 0.10.1, uploaded 2022-01-31. — [PyPI tikzplotlib](https://pypi.org/pypi/tikzplotlib/json). The GitHub repo is not archived; its last push was 2024-08-16. — [GitHub API nschloe/tikzplotlib](https://github.com/nschloe/tikzplotlib)
- Open issue #559 (2022-10): "matplotlib 3.6 deprecates pgf.common_texification". PR #597 (2024-02) would "Require matplotlib < 3.8"; PRs #603 and #604 (2024-04) would inline or replace it. All are still open. — [#559](https://github.com/nschloe/tikzplotlib/issues/559), [#597](https://github.com/nschloe/tikzplotlib/pull/597), [#603](https://github.com/nschloe/tikzplotlib/pull/603), [#604](https://github.com/nschloe/tikzplotlib/pull/604)
- The PGF backend can emit `.pgf` files to `\input` into LaTeX, giving text typeset by the document's own engine. — [matplotlib pgf docs](https://matplotlib.org/stable/users/explain/text/pgf.html)

### Inferences
- Native pgfplots offers perfect font matching and editable source in LaTeX. Its costs are slow compilation, TeX memory limits on large data, and a separate plotting language. That makes it reasonable for simple bar or line plots in a thesis, but a poor fit for t-SNE or dense heatmaps.

### Gaps
- I did not survey maintained forks of tikzplotlib (for example community forks on PyPI).

---

## 7. Hebrew / RTL text in figures

### Takeaway
**This changed in 2026.** Matplotlib 3.11 (June 2026) does bidi reordering and shaping natively through libraqm, so pass **logical-order** Hebrew strings directly. The old `python-bidi get_display()` workaround now draws the text backwards, silently. The user's env (3.11.2) was verified locally: a mixed Hebrew/English/number title rendered in correct RTL visual order with Times New Roman. For the XeLaTeX thesis, the PGF backend with polyglossia/bidi is the alternative when figure text must match the thesis's Hebrew typesetting exactly.

### Cited Findings
- Matplotlib 3.11.0 (released 2026-06-11/12) adds "Complex text layout with libraqm": support for "Languages that require advanced layout, such as Arabic or Hebrew", "Text that mixes left-to-right and right-to-left languages", ligatures and combining diacritics. "All advanced features require corresponding font support, and may require additional fonts over the builtin DejaVu Sans." — [What's new in Matplotlib 3.11.0](https://matplotlib.org/stable/release/prev_whats_new/whats_new_3.11.0.html); release record [Zenodo v3.11.0](https://zenodo.org/records/20654446)
- **Remove pre-shaping**: "the usual workaround for Arabic, Persian, Urdu and Hebrew was to reorder the string … with arabic_reshaper and python-bidi … Matplotlib now reorders the string itself, so a string that arrives already in visual order is reordered a second time and is drawn backwards. Nothing is raised … easy to ship without noticing." Guidance: on 3.11+, pass the logical string; to support older versions, branch on the matplotlib version. If the call cannot be changed, wrap the pre-processed string in U+202D LEFT-TO-RIGHT OVERRIDE … U+202C POP DIRECTIONAL FORMATTING. — [What's new 3.11.0](https://matplotlib.org/stable/release/prev_whats_new/whats_new_3.11.0.html)
- New `Text.set_language` / `language=` kwarg takes BCP 47 codes (for example `'he'`) and selects OpenType language-system behavior. A `fontfeatures=` kwarg passes HarfBuzz feature strings. — [What's new 3.11.0](https://matplotlib.org/stable/release/prev_whats_new/whats_new_3.11.0.html)
- libraqm auto-detects paragraph direction, which can be wrong when text starts with the opposite script or is only digits or punctuation. Setting RTL direction is recommended for mostly-RTL text. — [libraqm docs](https://host-oman.github.io/libraqm/raqm-Raqm.html) (via search summary; I found no matplotlib API in 3.11 that exposes paragraph direction).
- mplcairo (an alternative cairo backend) has long supported "complex text layout (right-to-left languages, etc.) … using Raqm (implemented in Matplotlib 3.11)". Raqm is optional for it and depends on LGPL Fribidi. Latest release 0.6.1 (2024-11). — [mplcairo README](https://github.com/matplotlib/mplcairo), [PyPI](https://pypi.org/pypi/mplcairo/json)
- python-bidi 0.6.x ships two implementations: the legacy pure-Python V5 algorithm (`from bidi.algorithm import get_display`) and a wrapper of the Rust `unicode-bidi` crate (`from bidi import get_display`). It takes a `base_dir` ('L' or 'R') override. arabic_reshaper is only needed for Arabic contextual forms; Hebrew has no joining, but it does have final forms that are separate code points. — [python-bidi on PyPI](https://pypi.org/project/python-bidi/)
- Local verification (this machine, matplotlib 3.11.2, `font.family='Times New Roman'`): `ax.set_title('שגיאה עובדתית (factual error) 2023')` rendered as "2023 (factual error) שגיאה עובדתית" read left to right. Hebrew sits on the right, the parenthesized English stays intact, and the number sits at the far left. That is correct for an RTL paragraph. Test output is at /private/tmp/claude-502/s/963377836516/scratchpad/heb.png and heb.pdf.
- Fonts with Hebrew glyphs on macOS: Times New Roman, Arial (regular, bold, italic), Arial Unicode and SF Hebrew. All have letters and niqqud (local fontTools check). Culmus provides free Hebrew fonts (David CLM, Frank Ruehl CLM, etc.): "fifteen font families", latest release 0.140. — [Culmus project](https://culmus.sourceforge.io/)
- polyglossia (v2.13, 2026-09-11) has a Hebrew module, `gloss-hebrew.ldf` (`script=Hebrew`), with Hebrew numerals and calendar options. — [CTAN polyglossia](https://ctan.org/pkg/polyglossia), [gloss-hebrew.ldf](https://raw.githubusercontent.com/reutenauer/polyglossia/master/tex/gloss-hebrew.ldf)
- The PGF backend with XeLaTeX supports any system font, and Unicode works directly "but glyph coverage depends on the chosen font". — [matplotlib pgf docs](https://matplotlib.org/stable/users/explain/text/pgf.html)
- Font fallback lists such as `family=['Times New Roman','Arial']` let mixed strings take glyphs from a second font. — [matplotlib Fonts](https://matplotlib.org/stable/users/explain/text/fonts.html)

### Inferences
- **Recipe A (default, the user's setup with matplotlib ≥ 3.11):**
```python
import matplotlib as mpl; assert mpl.__version__ >= "3.11"
mpl.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman"], "pdf.fonttype": 42})
ax.set_title("שגיאה עובדתית", language="he")   # logical order, NO get_display
```
  Version guard for old environments: `if Version(mpl.__version__) < Version("3.11"): s = get_display(s)`.
- **Recipe B (thesis, exact match with XeLaTeX Hebrew typesetting):**
```python
mpl.use("pgf")
mpl.rcParams.update({"pgf.texsystem": "xelatex", "pgf.rcfonts": False,
  "pgf.preamble": "\n".join([r"\usepackage{polyglossia}",
     r"\setdefaultlanguage{english}", r"\setotherlanguage{hebrew}",
     r"\setmainfont{Times New Roman}",
     r"\newfontfamily\hebrewfont[Script=Hebrew]{Times New Roman}"])})
ax.set_xlabel(r"\texthebrew{שגיאה עובדתית}")
```
  Caveat: matplotlib measures text for layout with its own font engine, and bidi inside TeX may differ, so check alignment. Polyglossia preamble details should be tested; I did not compile this locally because xelatex is not installed.
- Mixed-direction pitfalls: a label that starts with Latin or a digit is auto-detected as an LTR paragraph, which puts the Hebrew on the wrong side for an RTL reader. Prefix U+200F RIGHT-TO-LEFT MARK (`"‏"`) to force RTL base direction, or U+200E for LTR. Parentheses and brackets are mirrored characters, so their visual shape depends on resolved direction. Short labels, one language per label, avoid most problems.
- In an English ACL paper, consider whether Hebrew in plots is needed at all. Translated English labels with Hebrew in a table or example box are often clearer for reviewers.
- TikZ / draw.io diagrams: in TikZ under XeLaTeX, use node text `\texthebrew{...}` with polyglossia (same font setup as the thesis). In draw.io, export to PDF with fonts embedded and check with `pdffonts`, or export to SVG. I found no source on draw.io bidi quality.

### Gaps
- I found no matplotlib 3.11 API to set paragraph base direction explicitly; the workaround is RLM/LRM marks (Unicode bidi algorithm behavior, not matplotlib-documented).
- I did not fetch a Hebrew-specific matplotlib issue thread, so the RTL status cited is from the 3.11 release notes.

---

## 8. Presenting Hebrew examples in NLP papers (transliteration, gloss, translation)

### Takeaway
Use the Leipzig three-line format: object language (Hebrew script and/or transliteration), a word-aligned gloss with hyphenated morphemes and small-caps category labels, then a quoted free translation.

### Cited Findings
- Leipzig Glossing Rules: the object-language line, an interlinear gloss left-aligned word by word (Rule 1), and a free translation in single quotes. Rule 2: morphemes are separated by hyphens with equal hyphen counts in the example and the gloss, and clitics by "=". Rule 3: grammatical labels in upper case, usually small capitals, with a standard abbreviation list in the appendix. The text is the Feb 2008 revision, page last changed 2015-05-31. — [Leipzig Glossing Rules (MPI-EVA)](https://www.eva.mpg.de/lingua/resources/glossing-rules.php)
- The rules do not cover transliteration of non-Latin scripts. — [Leipzig Glossing Rules](https://www.eva.mpg.de/lingua/resources/glossing-rules.php)

### Inferences
- For Hebrew, a common pattern is: line 1 in Hebrew script (rendered RTL via polyglossia `\texthebrew`), line 2 a Latin transliteration segmented per Leipzig Rule 2, line 3 the gloss, line 4 'translation'. LaTeX packages like `expex`/`gb4e`/`langsci-gb4e` handle alignment. Glossing packages align left to right, so put Hebrew script on its own unaligned line.

### Gaps
- I did not survey concrete Hebrew/Arabic NLP papers (for example from ACL Anthology) for their example-presentation conventions, or a standard Hebrew romanization (such as the Academy of the Hebrew Language 2006 rules). Both remain open.
