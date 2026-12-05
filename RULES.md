# Monograph Authoring Rules and Editorial Standards

This document governs every chapter, TikZ figure, pseudocode listing, and script in *Modern Sequence Modeling: From State Dynamics to Continuous Foundation Models*.

This book is a **research monograph**, not an undergraduate textbook. It assumes familiarity with the mathematical foundations of deep learning (optimization, automatic differentiation, residual networks, baseline Transformers, basic state-space models, and GPU memory hierarchies) and addresses researchers and practitioners building modern sequence and time-series foundation models.

---

## 1. Voice, Structure, and Anti-AI-Slop Mandate

The prose is crisp, direct, scholarly English — modeled on Stephen Boyd & Lieven Vandenberghe (*Convex Optimization*), Trevor Hastie, Robert Tibshirani & Jerome Friedman (*The Elements of Statistical Learning*), and technical research monographs.

### Strictly Forbidden Patterns (Zero Tolerance)

1. **Title Simplicity Rule**:
   - Chapter (`#`), section (`##`), and subsection (`###`) titles MUST be concise plain noun phrases (typically 2–5 words; maximum 7 words).
   - **NEVER** put `&` in any heading.
   - **NEVER** put `:` (colon subtitles) in section (`##`) or subsection (`###`) headings.
   - **NEVER** write three-item parallel lists (`A, B, and C`) in headings.
   - **NEVER** use blog-post or meta-rubric titles such as:
     - `Motivation and Problem Formulation`
     - `Diagnostic Probes` / `Failure Modes` / `Common Pitfalls`
     - `Seminar Notes` / `Critical Trade-offs` / `Key Takeaways`
     - `Summary` / `Conclusion` / `Wrap-Up` / `Putting It All Together`
     - `Real-World Case Studies` / `Industry Applications`
     - `Intuition Check` / `Deep Dive`

2. **Anti-Catalog Rule (No Paper-by-Paper Laundry Lists)**:
   - Organize sections by **mathematical mechanism, state structure, or algorithmic operator** — NEVER by arXiv chronology or bare model names (`4.1 RetNet`, `4.2 GLA`, `4.3 ABC`).
   - Do not repeat a mechanical four-paragraph template ("Paper X proposed... However, it suffered from... To address this, Paper Y proposed..."). Each transition between constructions must follow from a proven mathematical or systems bottleneck.

3. **Zero Throat-Clearing and Anti-Parallelism**:
   - The **first sentence of every chapter** must directly state a concrete mathematical tension, structural constraint, or formal problem — NEVER generic throat-clearing such as *"In recent years..."*, *"Transformer architectures have revolutionized..."*, *"Despite their remarkable success..."*, *"In the rapidly evolving landscape of..."*, or *"In this chapter, we explore..."*.
   - **NEVER** use promotional or conversational filler: *"delve into"*, *"game-changer"*, *"paradigm shift"*, *"paves the way"*, *"unlocks"*, *"bridges the gap"*, *"harness the power of"*, *"let's dive in"*, *"crucially,"*, *"remarkably,"*, *"notably,"*, *"it is worth noting"*, or fake seminar banter (*"imagine we are in a lab meeting..."*).
   - Avoid rhetorical parallel triads (*"Not only X, but also Y"*; *"From A to B, and from C to D"*) and bullet-point walls masquerading as prose.

4. **Mandatory Critical Rigor (No Abstract Parroting)**:
   - Never repeat marketing claims from paper abstracts uncritically.
   - Whenever an architecture or operator is introduced, state explicitly:
     1. The exact mathematical defect of its predecessor that it resolves.
     2. The exact new cost it introduces (state capacity, eigenvalue restriction, numerical stability, or hardware utilization).
     3. The concrete regime or synthetic/continuous setting where it breaks down.
   - Never assemble uncontrolled benchmark tables mixing incomparable model sizes, token budgets, or training recipes. Compare architectures by **provable mathematical properties** (state dimension, transition rank, eigenvalue support, circuit complexity, arithmetic intensity) or **controlled ablations** with explicitly stated experimental parity.

5. **Domain Discipline (Zero Junk Quantitative Finance Literature)**:
   - Ground all exposition exclusively in primary machine learning, signal processing, control theory, numerical linear algebra, systems, and general time-series foundation modeling literature.
   - Never cite speculative trading papers or invent fabricated alpha/return backtests. Where continuous streams motivate multivariate panels, causal normalization, volatility/dispersion heads, or low-SNR scaling, treat them strictly as general properties of non-stationary stochastic processes.

---

## 2. Monograph Components (Replacing Textbook Homework)

Unlike a teaching textbook, chapters do **NOT** include `## Exercises`, Solutions Manuals, or `## Laboratory` Colab homework links. Instead, every chapter contains:

1. **Continuous Mathematical Prose**: ~4,500–6,500 words of dense, rigorous analysis with numbered equations integrated grammatically into sentences, native Quarto `Definition`, `Proposition`, `Theorem`, `Lemma`, `Corollary`, `Example`, `Proof`, and `Remark` environments.
2. **Canonical Comparison Tables**: Where multiple operators are analyzed, map every variant into the single global notation of `NOTATION.md` inside clean Markdown/booktabs tables.
3. **Compact Algorithmic / Tensor-Contraction Pseudocode**: Where an operator's implementation or chunkwise parallelization is non-obvious, embed concise 15–35 line Python/PyTorch-style tensor listings with explicit shape comments (`# [B, H, N, C, d_k]`), focusing on the exact contraction structure rather than framework boilerplate.
4. **3–4 Original Publication-Grade TikZ Figures** per chapter.
5. **One Standard Unnumbered Back-Matter Section**:
   - `## Bibliographic Notes {.unnumbered}` — scholarly, critical synthesis tracing primary sources (all `@citekey` entries verified in `references.bib`), clarifying terminology discrepancies across papers, and pointing out genuine open problems.

---

## 3. Quarto Markdown and LaTeX Hygiene

All chapters live in `chapters/chXX-*.qmd` and must compile cleanly under both Quarto HTML (`katex`) and Quarto PDF (`pdflatex`).

### Labels and Cross-References
- Chapter heading: `# Chapter Title {#sec-chXX}`
- Sections: `## Section Title {#sec-chXX-topic}`
- Subsections: `### Subsection Title {#sec-chXX-subtopic}`
- Cross-reference prefixes: `ch01-` through `ch12-` on all `#sec-`, `#eq-`, `#fig-`, `#def-`, `#thm-`, `#prp-`, `#lem-`, `#cor-`, `#exm-`, `#tbl-` labels so IDs are globally unique.
- Use Quarto cross-references (`@sec-ch04`, `@eq-ch06-delta-update`, `@thm-ch06-eigenvalues`, `@fig-ch04-interference`) and citations (`[@yang2024deltanet]`, `@dao2024mamba2`). Never use broken `(@key)` parenthetical citations without brackets — always use `[@key]` for parenthetical citations and `@key` for in-text citations.

### Math Formatting Rules
- **NEVER** write `\!\left(`, `\!\left[`, or `\!\left\{` (negative thin spaces before opening delimiters cause colliding symbols in KaTeX and pdflatex). Write `\operatorname{softmax}\left( ... \right)` or `\operatorname{softmax}(...)` cleanly.
- Use `\varepsilon` (never `\epsilon`), `\mathbb{I}[\cdot]` for indicators, `\widetilde{\mathbf{A}}` / `\widehat{\mathbf{S}}` for wide accents, `\operatorname{FLOPs}` for FLOP counts.
- Keep display equations within column width so PDF compilation produces zero overfull `\hbox` overflows — split long derivations cleanly with `\begin{aligned}...\end{aligned}` inside `$$...$$`.
- Never begin a line inside `$$...$$` with a bare `-`, `+`, or `*` followed by whitespace (Pandoc misparses it as a list); prefix with `{}` if a continuation line starts with a binary operator, e.g., `{} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top`.
- Use only standard AMS-LaTeX macros plus operators declared in `styles/preamble.tex`.
- **Canonical Notation Mandate**: Strictly obey `NOTATION.md`. Original paper notation may be noted in parentheses once upon first mention, then discarded in favor of canonical notation.

---

## 4. TikZ Figure Standards

Every chapter includes **3 original TikZ/PGFPlots figures** placed in `figures/chXX/figXX_YY_short_name.tex`.

1. Standalone-compilable using `\input{../../styles/tikz-styles.tex}`.
2. Embed without extension: `![Caption text.](../figures/chXX/figXX_YY_short_name){#fig-chXX-name width="85%"}`.
3. Use ONLY the shared muted palette (`dlBlue`, `dlTeal`, `dlAmber`, `dlCoral`, `dlPurple`, `dlSlate`, `dlGray`, and their `*Fill` counterparts).
4. Annotate architectural edges with explicit tensor shapes (`[B, T, d]`, `[B, H, d_k, d_v]`) using `tensoredge`.
5. Zero text clipping, zero arrow-label overlap, generous spacing (`node distance`, `inner sep=8pt–12pt`).
6. Every figure MUST be compiled via `python3 scripts/build_figures.py --chapter chXX` and visually inspected via its rendered PNG in `build/figure_previews/chXX/` before a chapter is considered complete.
