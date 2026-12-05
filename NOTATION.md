# Global Mathematical Notation

Every chapter, equation, table, pseudocode listing, and TikZ figure MUST use this single canonical notation. When introducing a paper whose original notation differs, state the mapping once in parentheses and use the canonical symbol thereafter.

---

## 1. Core Objects and Typography

| Object | Notation | Convention |
|---|---|---|
| Scalar | Italic lowercase | $x, y, \alpha, \beta, \gamma, \eta, \lambda, \varepsilon$ (always `\varepsilon`, never `\epsilon`) |
| Dimensions and constants | Uppercase or standard lowercase | $B, C, T, H, K, L, M, N, P, d, d_k, d_v, d_c$ |
| Column vector | Bold upright lowercase (`\mathbf{}`) | $\mathbf{x}_t, \mathbf{u}_t, \mathbf{k}_t, \mathbf{v}_t, \mathbf{q}_t, \mathbf{o}_t, \mathbf{y}_t$ |
| Greek vector | Bold italic (`\boldsymbol{}`) | $\boldsymbol{\theta}, \boldsymbol{\mu}, \boldsymbol{\sigma}, \boldsymbol{\alpha}_t, \boldsymbol{\varepsilon}_t$ |
| Matrix | Bold upright uppercase (`\mathbf{}`) | $\mathbf{S}_t, \mathbf{A}_t, \mathbf{G}_t, \mathbf{M}, \mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{W}, \mathbf{P}_t$ |
| Greek matrix | Bold uppercase (`\boldsymbol{}`) | $\boldsymbol{\Sigma}_t, \boldsymbol{\Lambda}, \boldsymbol{\Theta}$ |
| Higher-order tensor | Bold sans-serif (`\boldsymbol{\mathsf{}}`) | $\boldsymbol{\mathsf{X}} \in \mathbb{R}^{B \times T \times C}$ |
| Sets, spaces, distributions | Calligraphic (`\mathcal{}`) | $\mathcal{F}, \mathcal{X}, \mathcal{Y}, \mathcal{D}, \mathcal{N}$ |
| Number fields | Blackboard bold (`\mathbb{}`) | $\mathbb{R}, \mathbb{C}, \mathbb{Z}, \mathbb{N}$ |

---

## 2. Standard Dimensions

| Symbol | Meaning |
|---|---|
| $B$ | Mini-batch size |
| $T$ | Raw discrete time length ($t = 1, \dots, T$) |
| $L$ | Token / patch sequence length after front-end framing (or layer count $L_{\mathrm{layers}}$ when disambiguated; use $L$ for layers when sequence length is $T$, and $N_p$ for number of patches to avoid collision!) |
| $P$ | Patch length (number of time steps per patch) |
| $S_p$ | Patch stride |
| $C$ | Number of input variates / channels (or entities in a panel $N$) |
| $H$ | Forecast horizon (in Part I & III); number of attention / recurrence heads $n_h$ (always use $n_h$ for head count when forecast horizon $H$ is in scope, or $H$ when purely in Part II with explicit local definition!) |
| $d$ | Model residual-stream width |
| $d_k, d_v$ | Per-head key/state dimension and value dimension (state matrix has shape $d_v \times d_k$ or $d_k \times d_v$ — see Section 3!) |
| $d_c$ | Latent KV compression dimension (MLA) or SSM state dimension $N_s$ |
| $M$ | Number of memory slots (ABC) or chunk size $B_c$ (Chapter 9; always use $B_c$ for chunk length so it never collides with batch $B$ or channels $C$!) |

**CRITICAL DISAMBIGUATION RULE**:
- **Chunk length** in Chapter 9 is always $B_c$ (with $N_c = T / B_c$ chunks, chunk index $m \in \{0, \dots, N_c - 1\}$).
- **Number of heads** is $n_h$ across the book (so $H$ is unambiguously reserved for **forecast horizon** and Hessian / Householder matrices $\mathbf{H}_t$).
- **Number of layers** is $L$ (layer index $\ell = 1, \dots, L$ in parenthesized superscript, e.g. $\mathbf{u}_t^{(\ell)}$), while **number of patches** is $N_p$.

---

## 3. Canonical Sequence and State-Space Notation (STRICT)

All temporal operators operate on an embedded input sequence $\mathbf{u}_{1:T}$ with $\mathbf{u}_t \in \mathbb{R}^d$ (produced from raw observations $\mathbf{x}_{1:T} \in \mathbb{R}^{T \times C}$ by the input front-end).

### Matrix State Convention (Single Layout Across All Chapters!)
We adopt the **row-key / column-value** convention (matching Yang et al. DeltaNet / GLA / Mamba-2 SSD):
- Query, key, and value column vectors at step $t$:
  $$\mathbf{q}_t \in \mathbb{R}^{d_k}, \qquad \mathbf{k}_t \in \mathbb{R}^{d_k}, \qquad \mathbf{v}_t \in \mathbb{R}^{d_v}.$$
- Associative memory / recurrent state matrix at step $t$:
  $$\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}.$$
- Linear readout at step $t$:
  $$\mathbf{o}_t = \mathbf{S}_t \mathbf{q}_t \in \mathbb{R}^{d_v}.$$
- Canonical general linear state transition (right-multiplying by the $d_k \times d_k$ transition operator $\mathbf{A}_t$):
  $$\mathbf{S}_t = \mathbf{S}_{t-1} \mathbf{A}_t + \mathbf{v}_t \mathbf{k}_t^\top \qquad \text{(or with step size } \beta_t \mathbf{v}_t \mathbf{k}_t^\top\text{)}.$$
  *(Note: When an elementwise Hadamard decay matrix $\mathbf{G}_t \in \mathbb{R}^{d_v \times d_k}$ is used, as in full outer-product GLA, write $\mathbf{S}_t = \mathbf{G}_t \odot \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$. In the column-decay / key-decay special case $\mathbf{G}_t = \mathbf{1}_{d_v} \boldsymbol{\alpha}_t^\top$, this reduces cleanly to $\mathbf{S}_t = \mathbf{S}_{t-1} \operatorname{diag}(\boldsymbol{\alpha}_t) + \mathbf{v}_t \mathbf{k}_t^\top$.)*

### Canonical Translation Table Across Primary Papers

Every author MUST translate original paper notation into this table:

| Architecture | Canonical State Update (Use THIS) | Original Paper Symbols (Cite Once) |
|---|---|---|
| Linear Attention | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \phi(\mathbf{k}_t)^\top$ | $\mathbf{s}_i, \phi(\mathbf{K}_i)$ |
| RetNet | $\mathbf{S}_t = \gamma \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$, $\gamma \in (0,1)$ fixed per head | $\mathbf{S}_n, \gamma$ |
| Gated RFA | $\mathbf{S}_t = \alpha_t \mathbf{S}_{t-1} + (1 - \alpha_t) \mathbf{v}_t \phi(\mathbf{k}_t)^\top$, $\alpha_t \in (0,1)$ | $g_t, \mathbf{S}_t$ |
| ABC | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \boldsymbol{\pi}_t^\top$, $\mathbf{Z}_t = \mathbf{Z}_{t-1} + \mathbf{k}_t \boldsymbol{\pi}_t^\top$ (bounded slots $M$) | $\tilde{\mathbf{V}}_t, \tilde{\mathbf{K}}_t, \boldsymbol{\alpha}_t$ |
| GLA (key-gated) | $\mathbf{S}_t = \mathbf{S}_{t-1} \operatorname{diag}(\boldsymbol{\alpha}_t) + \mathbf{v}_t \mathbf{k}_t^\top$, $\boldsymbol{\alpha}_t \in (0,1)^{d_k}$ | $\mathbf{S}_t, \mathbf{G}_t = \mathbf{1}\boldsymbol{\alpha}_t^\top$ |
| Mamba-1 (S6) | $\mathbf{h}_t = \overline{\mathbf{A}}_t \mathbf{h}_{t-1} + \overline{\mathbf{B}}_t u_t$ (per channel; vectorized $\mathbf{S}_t = \mathbf{G}_t \odot \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$) | $\bar{\mathbf{A}}_t, \bar{\mathbf{B}}_t, \Delta_t, \mathbf{C}_t$ |
| Mamba-2 (SSD) | $\mathbf{S}_t = \alpha_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$, $\alpha_t = \exp(-\Delta_t a) \in (0,1)$ | $a_t, \mathbf{B}_t, \mathbf{C}_t, \mathbf{x}_t$ |
| DFW / DeltaNet | $\mathbf{S}_t = \mathbf{S}_{t-1}(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top$, $\|\mathbf{k}_t\|_2 = 1$ | $\mathbf{W}_t, \mathbf{S}_t, \beta_t$ |
| Gated DeltaNet | $\mathbf{S}_t = \alpha_t \mathbf{S}_{t-1}(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top$ | $\mathbf{S}_t, \alpha_t, \beta_t$ |
| RWKV-7 (Goose) | $\mathbf{S}_t = \mathbf{S}_{t-1}(\operatorname{diag}(\boldsymbol{\alpha}_t) - \hat{\mathbf{k}}_t (\boldsymbol{\beta}_t \odot \hat{\mathbf{k}}_t)^\top) + \mathbf{v}_t \tilde{\mathbf{k}}_t^\top$ | $\mathbf{S}_t, \mathbf{w}_t, \mathbf{a}_t, \kappa_t$ |
| TTT / Titans | $\mathbf{W}_t = \alpha_t \mathbf{W}_{t-1} - \eta_t \nabla_{\mathbf{W}} \ell_{\mathrm{mem}}(\mathbf{W}_{t-1}; \mathbf{k}_t, \mathbf{v}_t)$ (with optional momentum $\mathbf{M}_t$) | $\mathcal{M}_t, \theta_t, \eta_t, \alpha_t$ |
| Online RLS / MesaNet | $\mathbf{S}_t = \mathbf{V}_{1:t} \boldsymbol{\Lambda}_t \mathbf{K}_{1:t}^\top (\mathbf{K}_{1:t} \boldsymbol{\Lambda}_t \mathbf{K}_{1:t}^\top + \lambda \mathbf{I})^{-1}$, covariance inverse $\mathbf{P}_t$ | $\mathbf{H}_t, \mathbf{P}_t, \lambda_t$ |
| Kalman Filter | Latent state $\mathbf{z}_t \in \mathbb{R}^{d_z}$, observation $\mathbf{x}_t \in \mathbb{R}^C$, covariance $\boldsymbol{\Sigma}_t$, Kalman gain $\mathbf{K}_t^{\mathrm{kal}}$ | Avoid clashing Kalman gain $\mathbf{K}_t^{\mathrm{kal}}$ with key matrix $\mathbf{K}$! |

---

## 4. Operators and Calculus

| Concept | Notation |
|---|---|
| Transpose / Hermitian conjugate | $\mathbf{A}^\top$, $\mathbf{A}^*$ |
| Hadamard product | $\mathbf{A} \odot \mathbf{B}$ |
| Matrix stacking over $t = 1, \dots, T$ | $\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{T \times d_k}$, $\mathbf{V}, \mathbf{O} \in \mathbb{R}^{T \times d_v}$ (row $t$ is $\mathbf{q}_t^\top, \mathbf{k}_t^\top, \mathbf{v}_t^\top, \mathbf{o}_t^\top$) |
| Causal mask / lower-triangular mask | $\mathbf{M} \in \mathbb{R}^{T \times T}$ with $M_{tj} = 0$ for $j > t$ |
| Semiseparable decay mask | $L_{tj} = \prod_{s=j+1}^t \alpha_s$ for $t \ge j$, $0$ for $t < j$ |
| Norms | $\|\mathbf{x}\|_2$, $\|\mathbf{W}\|_F$, $\|\mathbf{W}\|_2$ (spectral / operator norm) |
| Trace, determinant, diagonal, rank | $\operatorname{tr}(\mathbf{A})$, $\det(\mathbf{A})$, $\operatorname{diag}(\mathbf{v})$, $\operatorname{rank}(\mathbf{A})$ |
| Indicator | $\mathbb{I}[\cdot]$ |
| Wide accents | $\widetilde{\mathbf{K}}, \widehat{\mathbf{S}}, \overline{\mathbf{A}}_t$ |
| Expectation, variance, covariance | $\mathbb{E}[\cdot]$, $\operatorname{Var}(\cdot)$, $\operatorname{Cov}(\cdot)$ |
| Proper scoring rules / divergence | $\mathcal{S}(p, y)$, $\operatorname{CRPS}(F, y)$, $\rho_\tau(e)$, $D_{\mathrm{KL}}(p \,\|\, q)$ |
| Complexity and FLOPs | $O(\cdot)$, $\Omega(\cdot)$, $\Theta(\cdot)$, $\operatorname{FLOPs}$ |
| Circuit complexity classes | $\mathsf{TC}^0$, $\mathsf{NC}^1$, $\mathsf{AC}^0$ |
| Tensor shapes | $[B, T, C]$, $[B, T, d]$, $[B, n_h, T, d_k]$, $[B, n_h, d_v, d_k]$, $[B, n_h, N_c, B_c, d_k]$ |
