# Monograph Syllabus and Chapter Architecture

**Title**: *Modern Sequence Modeling: From State Dynamics to Continuous Foundation Models*

**Unifying Spine**: How to construct a scalable, strictly causal foundation model for non-stationary, noisy, multivariate continuous time streams — grounded in classical filtering (Part I), driven by the mathematical hierarchy of frontier sequence state operators (Part II), and scaled to pooled multivariate panels with multi-head pre-training (Part III).

---

## Part I: Continuous Streams (Chapters 1–2)

### Chapter 1: Causal Sequence Modeling (`chapters/ch01-causal-sequence-modeling.qmd`, `#sec-ch01`)
- **Core Goal**: Formulate continuous multivariate time-series prediction as causal conditional density estimation and online filtering, establishing the central compression-versus-retrieval dilemma that drives Parts II and III.
- **Sections** (plain noun phrases, no `&`, no `:`, no triads):
  - `## Continuous Temporal Processes` (`#sec-ch01-processes`) — stochastic processes $\mathbf{x}_{1:T} \in \mathbb{R}^{T \times C}$, causal factorization, multi-horizon targets $\mathbf{y}_{t+1:t+H}$, strict causality as zero upper-triangular Jacobian.
  - `## Linear Gaussian Filtering` (`#sec-ch01-kalman`) — exact derivation of the discrete-time Kalman filter (predict + innovate + covariance update with gain $\mathbf{K}_t^{\mathrm{kal}}$), proving optimality under stationary linear-Gaussian dynamics and showing why innovation-driven state correction is the archetype for modern neural memory.
  - `## Nonstationarity and Regime Shifts` (`#sec-ch01-nonstationarity`) — covariance drift, heavy tails, abrupt regime switches, and why fixed-window Markov truncation or static LTI filters incur irreducible bias.
  - `## The State Compression Tradeoff` (`#sec-ch01-tradeoff`) — exact contrast between non-parametric growing memory (`O(T)` state) and fixed-size parametric compression (`O(1)` state), proving an information-theoretic lower bound on lossless retrieval (copying requires $\Omega(T)$ state bits) and defining the four core mathematical benchmarks used throughout the book (associative recall, finite-state tracking, exact copy, abrupt regime forgetting).
  - `## Bibliographic Notes {.unnumbered}`
- **Figures (`figures/ch01/`)**:
  - `fig01_01_causal_filtering_pipeline.tex` — schematic of raw multivariate stream $\mathbf{x}_{1:T}$ through causal state evolution $\mathbf{S}_{t-1} \to \mathbf{S}_t$ and multi-horizon conditional density readout.
  - `fig01_02_kalman_innovation_loop.tex` — prediction-innovation-correction feedback loop of the Kalman filter with explicit tensor shapes and covariance propagation.
  - `fig01_03_compression_retrieval_frontier.tex` — PGFPlots analytical trade-off curve comparing per-step memory footprint vs. exact recall horizon for non-parametric attention, fixed-state recurrences, and hybrid stacks.

### Chapter 2: Input Representations (`chapters/ch02-input-representations.qmd`, `#sec-ch02`)
- **Core Goal**: Convert raw, non-stationary continuous observations $\mathbf{x}_{1:T} \in \mathbb{R}^{T \times C}$ into well-conditioned embedded sequences $\mathbf{u}_{1:N_p} \in \mathbb{R}^{N_p \times d}$ without lookahead leakage.
- **Sections**:
  - `## Causal Instance Normalization` (`#sec-ch02-normalization`) — why batch/global standardization fails under drift; standard RevIN vs. strictly causal rolling/EWMA reversible normalization; mathematical proof of lookahead bias from non-causal window statistics and variance-stabilizing transforms (log-modulus / arcsinh).
  - `## Temporal Patching` (`#sec-ch02-patching`) — framing continuous bars into patches of length $P$ and stride $S_p$, reducing sequence length $T \to N_p = \lfloor (T-P)/S_p \rfloor + 1$; spectral aliasing / Nyquist analysis of patching vs. multi-scale strided convolutions; causality boundaries when patching overlaps prediction horizons.
  - `## Continuous Projections Versus Discretization` (`#sec-ch02-discretization`) — linear/MLP continuous patch embeddings vs. uniform/quantile binning (Chronos) vs. vector quantization (VQ-VAE); quantization error bounds vs. tail truncation under scale shift.
  - `## Irregular Sampling and Time Encodings` (`#sec-ch02-time-encodings`) — calendar/periodic Fourier features, inter-arrival elapsed times $\Delta \tau_t$, missingness indicator channels, and causal forward-fill masking.
  - `## Bibliographic Notes {.unnumbered}`
- **Figures (`figures/ch02/`)**:
  - `fig02_01_causal_revin_diagram.tex` — side-by-side comparison of leaking full-window RevIN vs. strictly causal rolling normalization and inverse denormalization at the prediction head.
  - `fig02_02_patching_stride_geometry.tex` — temporal patching diagram showing raw bars $[B, T, C]$, patch window $P$, stride $S_p$, causal alignment boundary, and embedded sequence $[B, N_p, d]$.
  - `fig02_03_quantization_vs_continuous.tex` — PGFPlots curve comparing quantization MSE vs. dynamic range tail-clipping error across bin budgets $V$ under heavy-tailed (Student-$t$) vs. Gaussian inputs.

---

## Part II: Temporal Operators (Chapters 3–9)

### Chapter 3: Causal Attention (`chapters/ch03-causal-attention.qmd`, `#sec-ch03`)
- **Core Goal**: Analyze non-parametric growing-state causal attention as the retrieval ceiling, its geometric lag behavior on continuous streams, and modern compression mechanisms from the attention side.
- **Sections**:
  - `## Nonparametric Kernel Retrieval` (`#sec-ch03-kernel`) — causal softmax attention as Nadaraya-Watson kernel regression over an explicit history cache $\mathcal{M}_t = \{(\mathbf{k}_j, \mathbf{v}_j)\}_{j \le t}$; exact retrieval capacity and attention dilution under low-SNR continuous noise.
  - `## Relative Positional Geometry` (`#sec-ch03-position`) — RoPE phase rotation as spectral lag filtering, ALiBi exponential recency bias, NoPE implicit position via causal masking, and frequency aliasing under context extrapolation (NTK-aware scaling, YaRN).
  - `## Attention Sinks and Bounded Windows` (`#sec-ch03-sinks`) — mathematical proof of why softmax normalization forces excess probability mass onto initial/anchor tokens (attention sinks) when no past key matches; sliding-window attention with sink preservation.
  - `## Latent and Sparse Attention` (`#sec-ch03-latent-sparse`) — KV-cache memory wall; exact derivation of Multi-Head Latent Attention (MLA) with low-rank joint KV projection $\mathbf{c}_t \in \mathbb{R}^{d_c}$, matrix absorption during decoding, and decoupled RoPE; hardware-aligned Native Sparse Attention (NSA) combining compressed coarse blocks, top-$k$ fine selection, and local windows.
  - `## Bibliographic Notes {.unnumbered}`
- **Figures (`figures/ch03/`)**:
  - `fig03_01_attention_memory_taxonomy.tex` — visual comparison of causal attention masks: full causal, sliding window with sinks, and three-branch Native Sparse Attention (coarse + selected + local).
  - `fig03_02_mla_absorption_diagram.tex` — MLA training projection vs. inference matrix-absorption diagram showing KV cache compression from $2 n_h d_k$ down to $d_c + d_r$ per step.
  - `fig03_03_rope_lag_spectrum.tex` — PGFPlots curve of RoPE inner-product decay envelope across lag $\Delta t$ for base frequencies, NTK scaling, and YaRN interpolation.

### Chapter 4: Linear Recurrences (`chapters/ch04-linear-recurrences.qmd`, `#sec-ch04`)
- **Core Goal**: Map the entire family of additive and gated linear-time recurrences into ONE unified matrix-state equation and prove their exact structural capacity bottleneck.
- **Sections**:
  - `## Kernelized Linear Attention` (`#sec-ch04-linear-attn`) — rewriting dot-product attention via feature map $\phi$ as $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \phi(\mathbf{k}_t)^\top$, associative fast-weight memory (Schmidhuber), and why unbounded accumulation causes catastrophic saturation on long or non-stationary streams.
  - `## Decay and Gated Transitions` (`#sec-ch04-gating`) — systematic progression of forgetting operators in canonical notation: fixed scalar decay (RetNet), data-dependent scalar gating (Gated RFA), bounded-slot softmax memory control (ABC), and data-dependent vector/diagonal gating (GLA, RWKV-5/6). Includes the **Canonical Linear-Recurrence Taxonomy Table** mapping every model into $\mathbf{S}_t = \mathbf{G}_t \odot \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ (or slot-controlled equivalent).
  - `## Associative Recall Capacity` (`#sec-ch04-capacity`) — rigorous linear-algebraic proof of key superposition interference: when $K$ unit keys are written additively into $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$, exact zero-error retrieval requires orthogonality ($K \le d_k$), and random non-orthogonal keys incur retrieval MSE growing as $\Theta(K / d_k)$ (Johnson-Lindenstrauss / Welch-bound analysis).
  - `## Erasure Limitations` (`#sec-ch04-erasure`) — why scalar or diagonal decay $\mathbf{G}_t$ can only shrink memory globally or along fixed coordinate axes, never erase a stale value associated with a specific arbitrary key direction $\mathbf{k}_t$ without corrupting co-stored memories.
  - `## Bibliographic Notes {.unnumbered}`
- **Figures (`figures/ch04/`)**:
  - `fig04_01_matrix_state_recurrence.tex` — canonical matrix-state update diagram $\mathbf{S}_{t-1} \to \mathbf{S}_t$ with explicit shapes $[B, n_h, d_v, d_k]$, highlighting where scalar, diagonal, and slot gates enter.
  - `fig04_02_decay_operator_hierarchy.tex` — schematic comparison of transition matrix structures $\mathbf{A}_t$: identity (Linear Attn), fixed scalar $\gamma \mathbf{I}$ (RetNet), data-dependent scalar $\alpha_t \mathbf{I}$ (Gated RFA / Mamba-2), and diagonal $\operatorname{diag}(\boldsymbol{\alpha}_t)$ (GLA / RWKV-6).
  - `fig04_03_superposition_interference.tex` — PGFPlots analytical curve of additive associative-recall retrieval SNR vs. memory load ratio $K / d_k$ across head dimensions $d_k \in \{32, 64, 128, 256\}$.

### Chapter 5: State-Space Models (`chapters/ch05-state-space-models.qmd`, `#sec-ch05`)
- **Core Goal**: Connect continuous-time selective state spaces to the linear-recurrence taxonomy through Structured State-Space Duality (SSD), emphasizing adaptive timescales for continuous streams.
- **Sections**:
  - `## Continuous Timescales and Discretization` (`#sec-ch05-timescales`) — concise recap from Vol. 1 Ch 7 without repetition; interpreting input-dependent discretization step $\Delta_t$ as an adaptive effective sampling rate that stretches or compresses physical time during volatility bursts or quiet periods.
  - `## Selective State Spaces` (`#sec-ch05-mamba1`) — Mamba (S6) parameterization ($\Delta_t, \mathbf{B}_t, \mathbf{C}_t$ as functions of $\mathbf{u}_t$), diagonal state evolution, role of the preceding short depthwise causal convolution, and exact mapping into Chapter 4's canonical matrix state.
  - `## Structured State Space Duality` (`#sec-ch05-ssd`) — exact mathematical derivation of Mamba-2's SSD theorem: proving the isomorphism between $N_s$-state scalar-decay linear recurrences and $1$-semiseparable masked attention matrices $\mathbf{M} = \mathbf{L} \odot (\mathbf{Q}\mathbf{K}^\top)$ where $L_{tj} = \prod_{s=j+1}^t \alpha_s$.
  - `## The Semiseparable Hierarchy` (`#sec-ch05-hierarchy`) — exact placement of RetNet, GLA, Mamba-1, Mamba-2, and general rank-$r$ semiseparable operators inside the structured matrix hierarchy; analysis of where scalar-per-head decay trades expressivity for Tensor-Core throughput.
  - `## Bibliographic Notes {.unnumbered}`
- **Figures (`figures/ch05/`)**:
  - `fig05_01_adaptive_timescale.tex` — PGFPlots illustration of how input-dependent $\Delta_t$ modulates exponential decay kernel $\exp(-\sum \Delta_s a)$ under sudden regime shifts vs. static LTI decay.
  - `fig05_02_ssd_matrix_duality.tex` — dual diagram showing the $O(T)$ recurrent view of Mamba-2 side-by-side with its $1$-semiseparable lower-triangular matrix factor $\mathbf{L} \odot (\mathbf{Q}\mathbf{K}^\top)$.
  - `fig05_03_mamba2_block_shapes.tex` — Mamba-2 parallel projection block diagram (joint $\mathbf{x}, \mathbf{B}, \mathbf{C}, \Delta$ projection, short Conv1d, SSD core, RMSNorm gate) with exact tensor shapes.

### Chapter 6: The Delta Rule (`chapters/ch06-delta-rule.qmd`, `#sec-ch06`)
- **Core Goal**: Derive error-correcting associative memory (DFW, DeltaNet, Gated DeltaNet, RWKV-7) and prove how non-positive eigenvalues unlock state-tracking expressivity beyond Mamba and Transformers.
- **Sections**:
  - `## Error Correcting State Updates` (`#sec-ch06-derivation`) — deriving the delta rule from one step of online gradient descent on $\ell_t(\mathbf{S}) = \frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|_2^2$, producing $\mathbf{S}_t = \mathbf{S}_{t-1}(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top$ (DFW / DeltaNet); geometric proof that for unit keys $\|\mathbf{k}_t\|_2 = 1$ and $\beta_t = 1$, the operator projects out the old component along $\mathbf{k}_t$ before writing $\mathbf{v}_t$.
  - `## Gated and Generalized Delta Transitions` (`#sec-ch06-gated-delta`) — why pure DeltaNet cannot flush stale memory rapidly under abrupt regime change (it only updates along the current key direction $\mathbf{k}_t$); combining global exponential decay $\alpha_t$ with selective erasure to obtain **Gated DeltaNet** $\mathbf{S}_t = \alpha_t \mathbf{S}_{t-1}(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top$, and generalizing to diagonal-plus-low-rank (DPLR) transitions in **RWKV-7** (decoupled removal/replacement keys). Full updated **Canonical Transition Comparison Table**.
  - `## Spectral Geometry and Householder Reflections` (`#sec-ch06-spectral`) — exact eigenvalue analysis of $\mathbf{A}_t = \alpha_t(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)$: $(d_k - 1)$ eigenvalues equal to $\alpha_t$ and one eigenvalue equal to $\alpha_t(1 - \beta_t)$ along $\mathbf{k}_t$; exact stability condition $\|\mathbf{A}_t\|_2 \le 1 \iff \beta_t \in [0, 2]$ for $\|\mathbf{k}_t\|_2 = 1$, $\alpha_t \in [0, 1]$; why $\beta_t \in (1, 2]$ yields negative eigenvalues and exact Householder reflections at $\beta_t = 2$.
  - `## Finite State Tracking` (`#sec-ch06-state-tracking`) — formal circuit complexity analysis: why constant-depth Transformers and non-negative diagonal SSMs/Mamba/GLA are confined to $\mathsf{TC}^0$ (Merrill et al.) and cannot track parity or non-solvable group compositions ($S_5$), whereas allowing negative eigenvalues ($\beta_t \in (0, 2)$, Grazzi et al.) enables exact state tracking via products of Householder reflections (Cartan-Dieudonné theorem).
  - `## Bibliographic Notes {.unnumbered}`
- **Figures (`figures/ch06/`)**:
  - `fig06_01_delta_geometry.tex` — geometric vector diagram of $\mathbf{S}_{t-1}\mathbf{k}_t$, prediction residual $\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t$, orthogonal erasure ($\beta_t=1$), and Householder reflection ($\beta_t=2$).
  - `fig06_02_eigenvalue_spectrum.tex` — PGFPlots spectrum plot of the transition eigenvalue $\lambda(\beta) = \alpha(1-\beta)$ over $\beta \in [0, 2]$, partitioning monotonic forgetting ($\beta \in [0,1]$) vs. sign-flipping / oscillatory state tracking ($\beta \in (1,2]$).
  - `fig06_03_gated_deltanet_block.tex` — architecture block diagram of Gated DeltaNet showing $L_2$ key normalization, short causal convolutions on $\mathbf{q}, \mathbf{k}, \mathbf{v}$, decay/step gates $\alpha_t, \beta_t$, state transition, and gated RMSNorm readout.

### Chapter 7: Memory as Online Optimization (`chapters/ch07-online-memory.qmd`, `#sec-ch07`)
- **Core Goal**: Generalize the delta rule into a complete framework of test-time learning (TTT, Titans, Online RLS / MesaNet) and close the theoretical loop back to Chapter 1's Kalman filter.
- **Sections**:
  - `## Test Time Training Layers` (`#sec-ch07-ttt`) — viewing hidden state $\mathbf{W}_t$ as parameters of an inner self-supervised model $f(\cdot; \mathbf{W}_t)$ updated by online gradient descent $\mathbf{W}_t = \mathbf{W}_{t-1} - \eta_t \nabla \ell_{\mathrm{mem}}(\mathbf{W}_{t-1}; \mathbf{k}_t, \mathbf{v}_t)$; proving TTT-Linear recovers DeltaNet while TTT-MLP lifts memory capacity beyond linear rank-$d_k$ subspaces via nonlinear feature partitions; mini-batch (chunked) inner updates for parallelism.
  - `## Momentum and Surprise Gating` (`#sec-ch07-titans`) — **Titans** neural long-term memory: decomposing state evolution into an exponentially decayed momentum accumulator $\mathbf{M}_t = \eta_t \mathbf{M}_{t-1} - \theta_t \nabla \ell_{\mathrm{mem}}(\mathbf{W}_{t-1}; \mathbf{u}_t)$ and weight-decayed parameter update $\mathbf{W}_t = (1 - \alpha_t)\mathbf{W}_{t-1} + \mathbf{M}_t$; analyzing gradient norm as an online surprise signal and its failure mode under heavy-tailed outlier spikes in continuous streams.
  - `## Second Order Online Regression` (`#sec-ch07-rls`) — moving from first-order online gradient descent (LMS / DeltaNet) to exact exponentially weighted **Recursive Least Squares (RLS)** and **MesaNet**: deriving the Sherman-Morrison inverse covariance recursion $\mathbf{P}_t = \alpha_t^{-1}(\mathbf{P}_{t-1} - \frac{\mathbf{P}_{t-1}\mathbf{k}_t \mathbf{k}_t^\top \mathbf{P}_{t-1}}{\alpha_t + \mathbf{k}_t^\top \mathbf{P}_{t-1} \mathbf{k}_t})$, conjugate-gradient / matrix-free approximations, and proving faster convergence under ill-conditioned correlated keys (which are ubiquitous in continuous time series!).
  - `## Equivalence to Kalman Filtering` (`#sec-ch07-kalman-bridge`) — **closing the Chapter 1 loop**: proving the exact mathematical equivalence between exponentially weighted RLS / MesaNet and the linear-Gaussian Kalman filter under random-walk parameter drift, unifying classical control/signal filtering with modern deep sequence models in a single table.
  - `## Bibliographic Notes {.unnumbered}`
- **Figures (`figures/ch07/`)**:
  - `fig07_01_inner_outer_loop.tex` — bi-level optimization diagram showing outer-loop parameter learning ($\boldsymbol{\theta}$) wrapping inner-loop test-time memory optimization ($\mathbf{W}_{t-1} \to \mathbf{W}_t$).
  - `fig07_02_lms_vs_rls_conditioning.tex` — PGFPlots convergence comparison of first-order DeltaNet (LMS) vs. second-order RLS/MesaNet retrieval error under highly correlated keys (condition number $\kappa = 100$ vs. $\kappa = 1$).
  - `fig07_03_filtering_unification.tex` — structured architectural lineage map connecting Kalman Filter $\leftrightarrow$ RLS/MesaNet $\leftrightarrow$ Gated DeltaNet (LMS) $\leftrightarrow$ Titans/TTT.

### Chapter 8: Hybrid Architectures (`chapters/ch08-hybrid-architectures.qmd`, `#sec-ch08`)
- **Core Goal**: Explain why pure recurrent models and pure attention both sit below the Pareto frontier, and dissect the macro-architectural patterns of modern hybrid backbones.
- **Sections**:
  - `## The Hybrid Pareto Frontier` (`#sec-ch08-pareto`) — formalizing why interleaving fixed-state layers (Mamba-2 / Gated DeltaNet) with periodic full or sliding-window attention layers (e.g., 3:1 or 7:1 ratios as in Jamba, Zamba, Griffin, Samba, Gated DeltaNet-H) breaks the compression-vs-retrieval tradeoff; analyzing KV-cache savings vs. recall recovery.
  - `## Local Convolutional Circuits` (`#sec-ch08-short-conv`) — exact mechanistic role of short causal depthwise convolutions (kernel width $k \in \{3, 4\}$) inside Mamba, GLA, and DeltaNet: implementing n-gram / lag-shift circuits required for two-layer induction heads without consuming recurrent state rank.
  - `## Signal Stability in Deep Hybrids` (`#sec-ch08-stability`) — mismatch in activation scales and gradient norms between softmax attention sublayers and multiplicative state-space/delta sublayers; role of QK-Norm, output gating ($\mathbf{g}_t \odot \operatorname{RMSNorm}(\mathbf{o}_t)$), residual scaling, and sandwich normalization.
  - `## Conditional Computation` (`#sec-ch08-moe`) — combining hybrid temporal mixers with sparse Mixture-of-Experts FFNs (fine-grained experts, shared experts, auxiliary-loss-free bias load balancing); why regime-switching continuous streams naturally benefit from routing across specialized expert channels.
  - `## Bibliographic Notes {.unnumbered}`
- **Figures (`figures/ch08/`)**:
  - `fig08_01_hybrid_stack_patterns.tex` — comparative architectural stack diagram of Jamba-style interleaved hybrid, Zamba-style shared-attention hybrid, and Samba/Griffin local-window hybrid.
  - `fig08_02_induction_circuit_conv.tex` — mechanistic circuit diagram showing how a short causal Conv1d + recurrent state implements a lag-1 induction-head copy circuit.
  - `fig08_03_kv_memory_ratio.tex` — PGFPlots chart of inference KV/state memory footprint vs. sequence length $T$ across pure Transformer, MLA, 3:1 Hybrid, 7:1 Hybrid, and pure Gated DeltaNet.

### Chapter 9: Chunkwise Parallelism (`chapters/ch09-chunkwise-parallelism.qmd`, `#sec-ch09`)
- **Core Goal**: Show why hardware-algorithm co-design determines which sequence operators survive at scale, deriving chunkwise dual forms, WY/UT representations for DeltaNet, and streaming inference carryover.
- **Sections**:
  - `## Why Prefix Scans Stall on Accelerators` (`#sec-ch09-scan-bottleneck`) — roofline arithmetic-intensity analysis (building on Vol. 1 Ch 15) proving that Blelloch parallel associative scans perform $O(d_k d_v)$ memory traffic per $O(d_k d_v)$ FLOPs (arithmetic intensity $\approx 1$), pinning them to HBM bandwidth while leaving Tensor Cores idle.
  - `## Chunkwise Dual Forms` (`#sec-ch09-chunk-dual`) — partitioning length $T$ into $N_c = T / B_c$ chunks of length $B_c$ (typically $64$–$128$): decomposing output $\mathbf{O}_{[m]}$ into an **inter-chunk** state contribution ($\mathbf{Q}_{[m]} \mathbf{S}_{[m]}^\top$) and an **intra-chunk** masked matmul ($\mathbf{M}_{[m]} \odot (\mathbf{Q}_{[m]} \mathbf{K}_{[m]}^\top)) \mathbf{V}_{[m]}$); exact derivation for Chunkwise GLA and Chunkwise Mamba-2 SSD, showing arithmetic intensity scales as $\Theta(B_c)$! Includes concise PyTorch/tensor-contraction pseudocode.
  - `## Parallelizing Householder Products` (`#sec-ch09-wy-transform`) — the central algorithmic breakthrough of DeltaNet and Gated DeltaNet: products of non-diagonal rank-1 matrices $\prod_{j=1}^{B_c} (\mathbf{I} - \beta_j \mathbf{k}_j \mathbf{k}_j^\top)$ cannot use simple cumulative scalar decay! Complete step-by-step derivation of the **WY / UT representation** $\mathbf{I} - \mathbf{W}_{[m]} \mathbf{K}_{[m]}^\top$ via solving a $B_c \times B_c$ unit lower-triangular linear system $(\mathbf{I} + \operatorname{tril}(\operatorname{diag}(\boldsymbol{\beta})\mathbf{K}\mathbf{K}^\top, -1))^{-1}$, plus extension to **Gated DeltaNet** with decay factors $\mathbf{L}_{[m]}$. Includes concise chunkwise DeltaNet pseudocode.
  - `## Streaming Inference and State Carryover` (`#sec-ch09-streaming`) — contrast between prefill (chunkwise parallel) and step-by-step online streaming ($O(1)$ per tick); state preservation across training truncation boundaries (truncated BPTT / state carryover) vs. naive sliding-window recomputation; numerical drift in long-horizon FP16/BF16 recurrences and FP32 state accumulation rules.
  - `## Bibliographic Notes {.unnumbered}`
- **Figures (`figures/ch09/`)**:
  - `fig09_01_chunkwise_decomposition.tex` — block-matrix decomposition of a length-$T$ sequence into $N_c$ chunks showing intra-chunk diagonal matmul blocks (blue) and inter-chunk recurrent state chain $\mathbf{S}_{[0]} \to \mathbf{S}_{[1]} \to \dots$ (teal).
  - `fig09_02_wy_triangular_pipeline.tex` — dataflow diagram of the Chunkwise Gated DeltaNet WY/UT algorithm: $B_c \times B_c$ triangular inversion, $\mathbf{W}_{[m]}, \mathbf{U}_{[m]}$ computation, inter-chunk state recurrence, and intra-chunk GEMM readout with exact tensor shapes.
  - `fig09_03_arithmetic_intensity_roofline.tex` — PGFPlots roofline comparison plotting parallel prefix scan vs. chunkwise matmul ($B_c = 16, 64, 128$) on an H100 BF16 roofline.

---

## Part III: Foundation Models (Chapters 10–12)

### Chapter 10: Multivariate Panels (`chapters/ch10-multivariate-panels.qmd`, `#sec-ch10`)
- **Core Goal**: Scale single-stream temporal operators to pooled panels of heterogeneous series (multi-instrument / multi-sensor foundation models).
- **Sections**:
  - `## Channel Independence` (`#sec-ch10-ci`) — mathematical analysis of pooling $N$ heterogeneous series through a single shared univariate/per-channel temporal backbone (PatchTST, TimesFM, Chronos): why weight sharing multiplies effective sample size by $N$, enforces cross-entity permutation equivariance, and avoids $O(C^2)$ overfitting in high-dimensional low-SNR panels; exact bias incurred when cross-series lead-lag dependencies exist.
  - `## Cross Variate Mixing` (`#sec-ch10-mixing`) — architectural mechanisms for modeling cross-sectional coupling without blowing up complexity: Inverted Attention (iTransformer — attention across variates, FFN across time), Factorized Axial Space-Time blocks (alternating temporal DeltaNet/SSM layers with cross-sectional attention), and Any-Variate Attention (Moirai — flattening variate-time patches with binary variate-identity bias).
  - `## Entity and Covariate Conditioning` (`#sec-ch10-conditioning`) — injecting static entity descriptors (asset class, sensor modality, sampling period) and known exogenous covariates via FiLM / AdaLN / prefix tokens; generalizing zero-shot to unseen entities at test time.
  - `## Asynchronous and Missing Channels` (`#sec-ch10-asynchronous`) — handling variable channel cardinality $C_i$ across pooled datasets, ragged calendars/halts, missingness masking in cross-sectional attention, and avoiding cross-entity information leakage in pooled batches.
  - `## Bibliographic Notes {.unnumbered}`
- **Figures (`figures/ch10/`)**:
  - `fig10_01_panel_topologies.tex` — four-panel tensor-axis schematic contrasting Channel-Independent, Early Channel-Mixing, Inverted Attention, and Factorized Space-Time (Temporal Operator + Cross-Sectional Attention).
  - `fig10_02_any_variate_packing.tex` — sequence packing diagram illustrating variable-cardinality multivariate sequences flattened with temporal and variate positional identifiers.
  - `fig10_03_ci_vs_mixing_bias_variance.tex` — PGFPlots analytical risk decomposition comparing Channel-Independent vs. full Channel-Mixing MSE as a function of panel dimension $C$ and sample length $T$ under low SNR.

### Chapter 11: Pre-training Objectives (`chapters/ch11-pretraining-objectives.qmd`, `#sec-ch11`)
- **Core Goal**: Design principled self-supervised and multi-head pre-training objectives for noisy continuous streams, explaining why auxiliary structural heads dramatically improve representation quality.
- **Sections**:
  - `## Temporal Pretraining Paradigms` (`#sec-ch11-paradigms`) — formal comparison of autoregressive next-patch prediction, causal multi-horizon direct forecasting, and masked patch reconstruction; why strict causality restricts bidirectional masking in streaming foundation models and how teacher forcing interacts with compounding multi-step rollout error.
  - `## Proper Scoring Rules and Readouts` (`#sec-ch11-scoring`) — moving beyond MSE (which collapses to conditional mean under heteroscedasticity and skewness): negative log-likelihood for heteroscedastic Gaussian / Student-$t$ / Mixture Density heads, multi-quantile Pinball loss and its connection to CRPS, and conditional Flow Matching readouts for multi-modal continuous trajectories.
  - `## Multi Head Auxiliary Pretraining` (`#sec-ch11-multihead`) — formalizing shared-backbone multi-head pre-training where a primary noisy directional target is trained jointly with higher-SNR structural auxiliary targets (local dispersion/volatility, signed activity/flow imbalance, tail indicators, autocorrelation structure). Proves via linear-representation / Fisher-information analysis why high-SNR auxiliary heads sharpen the shared state representation and reduce sample complexity for the low-SNR primary head.
  - `## Loss Balancing and Gradient Interference` (`#sec-ch11-balancing`) — heteroscedastic uncertainty weighting ($\frac{1}{2\sigma_k^2}\mathcal{L}_k + \log \sigma_k$), gradient norm balancing (GradNorm), and conflicting-gradient projection (PCGrad) across heads with wildly different SNR and noise scales.
  - `## Bibliographic Notes {.unnumbered}`
- **Figures (`figures/ch11/`)**:
  - `fig11_01_multihead_architecture.tex` — shared temporal backbone feeding heterogeneous prediction heads (mean/horizon head, scale/volatility head, flow/activity head, quantile/flow-matching head) with explicit shapes and loss weighting.
  - `fig11_02_scoring_rules_tail.tex` — PGFPlots comparison of gradient magnitude $|\partial \ell / \partial \hat{y}|$ under heavy-tailed residuals for MSE, Huber, Student-$t$ NLL, and Pinball quantile loss.
  - `fig11_03_gradient_conflict_geometry.tex` — geometric vector diagram of multi-head task gradients $\mathbf{g}_{\mathrm{primary}}, \mathbf{g}_{\mathrm{aux}}$, cosine conflict, and PCGrad / uncertainty-weighted composite update.

### Chapter 12: Scaling Continuous Models (`chapters/ch12-scaling-continuous-models.qmd`, `#sec-ch12`)
- **Core Goal**: Analyze how continuous foundation models behave as data, panel breadth, context, and parameters scale, and establish leakage-free streaming evaluation.
- **Sections**:
  - `## Irreducible Noise Floors` (`#sec-ch12-noise-floor`) — extending Chinchilla scaling laws $L(P, D) = L_\infty + A P^{-\alpha} + B D^{-\beta}$ to low-SNR continuous processes where $L_\infty$ dominates total loss; deriving excess-risk scaling $L - L_\infty$ and explaining why naive raw-loss inspection hides genuine scaling improvements while over-parameterization accelerates noise memorization.
  - `## Panel Versus Parameter Scaling` (`#sec-ch12-panel-scaling`) — distinguishing effective sample growth via longer histories ($T$), higher sampling frequency (increasing autocorrelation without proportional independent information), and broader pooled panels ($N$ series); effective sample size $N_{\mathrm{eff}}$ under temporal and cross-sectional correlation.
  - `## Leakage Free Evaluation` (`#sec-ch12-evaluation`) — formal taxonomy of subtle lookahead leaks in pooled continuous foundation models: overlapping forecast horizons across train/validation splits (embargo / purge intervals), non-causal normalization statistics, cross-entity leakage from contemporaneous pooled targets, and distribution shift across walk-forward evaluation folds.
  - `## Architecture Selection for Deployment` (`#sec-ch12-deployment`) — synthesizing the entire monograph into a rigorous decision matrix matching stream properties (SNR, horizon length, non-stationarity rate, cross-sectional coupling, latency budget) to concrete architectural choices across Attention, Mamba-2, Gated DeltaNet, Online RLS/TTT, and Hybrids.
  - `## Bibliographic Notes {.unnumbered}`
- **Figures (`figures/ch12/`)**:
  - `fig12_01_low_snr_scaling.tex` — PGFPlots log-log scaling curves contrasting raw total loss $L(C)$ (appearing flat near $L_\infty$) vs. excess risk $L(C) - L_\infty$ (clean power law) across compute budgets.
  - `fig12_02_walkforward_embargo.tex` — timeline diagram of strictly causal walk-forward evaluation showing training window, purge/embargo gap of width $H$, validation window, and rolling state warm-up without leakage.
  - `fig12_03_operator_decision_map.tex` — 2D regime map (context/non-stationarity axis vs. retrieval/coupling axis) locating Causal Attention, Mamba-2, Gated DeltaNet, Online RLS, and Hybrid architectures.
