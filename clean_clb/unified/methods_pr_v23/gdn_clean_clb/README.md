# Clean-CLB S=4 on Hybrid GDN+MHA (`gdn_clean_clb`)

Replaces the additive residual stream on the official 24-layer 3:1 Gated DeltaNet + Softmax MHA hybrid schedule (`18` `fla_chunk64` GDN layers + `6` full softmax Attention layers, `FFN 5504`, `+0.546%` FLOPs vs SSSL compute anchor) with 48 untied **Clean-CLB S=4** closed-loop Cayley $\mathrm{SO}(4)$ multi-stream residual transitions (`G = 24`, `S = 4`, `D_h = 64`, `rank_h = 24`, zero-copy 4-stream Walsh-Hadamard `xh` probe).

- **Pure residual discipline**: Official GDN `LinearMixer` (`fla_chunk64`) and softmax Attention blocks are untouched (`0` extra temporal convolutions in residual transitions, `0` n-gram tables, `0` cross-depth $x_0$ skips, `0` edits to shared backbone or optimizer code).
- **Heterogeneous mixer decoupling**: Orthogonal $\mathrm{SO}(4)$ working memory ($R = 3$ $(Q, K, V)$ stream mixes on the 6 softmax Attention layers, $R = 1$ drop-in on the 18 GDN and 24 MLP sublayers) isolates linear-state GDN writes from global softmax retrieval inside a single fused single-warp BF16 Triton kernel.
