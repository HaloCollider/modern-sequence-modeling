# Modern Sequence Modeling: From State Dynamics to Continuous Foundation Models

A research monograph on frontier causal sequence architectures and continuous time-series foundation models, organized around a single unifying progression from classical stochastic filtering through linear recurrences, selective state spaces, delta-rule updates, online test-time regression, hybrid backbones, hardware-aligned chunkwise kernels, and pooled multivariate foundation models.

<img src="assets/cover.png" alt="Modern Sequence Modeling: From State Dynamics to Continuous Foundation Models" width="320">

## Contents

| Part | Chapter | Topic |
|---|---|---|
| **I. Continuous Streams** | 1 | Causal Sequence Modeling |
| | 2 | Input Representations |
| **II. Temporal Operators** | 3 | Causal Attention |
| | 4 | Linear Recurrences |
| | 5 | State-Space Models |
| | 6 | The Delta Rule |
| | 7 | Memory as Online Optimization |
| | 8 | Hybrid Architectures |
| | 9 | Chunkwise Parallelism |
| **III. Foundation Models** | 10 | Multivariate Panels |
| | 11 | Pre-training Objectives |
| | 12 | Scaling Continuous Models |

## Building the Monograph

Requirements: TeX Live (`pdflatex`, TikZ/PGFPlots), `pdf2svg`, `poppler-utils`, Quarto CLI (`>= 1.5`), and Python 3.10+.

```bash
# Compile all standalone TikZ figures to PDF, SVG, and inspection PNGs
make figures

# Run editorial, anti-AI-slop, notation, figure, and citation audits
make audit

# Build HTML web monograph and PDF monograph
make html
make pdf
```

## Editorial Standards

- Unified cross-paper mathematical notation and symbol translation map: [`NOTATION.md`](NOTATION.md)
- Monograph editorial constitution and anti-AI-slop rules: [`RULES.md`](RULES.md)
- Twelve-chapter architecture and figure inventory: [`SYLLABUS.md`](SYLLABUS.md)
