# Clean-CLB S=4 on Looped Hyperloop (`hyperloop_clean_clb`)

Replaces Hyperloop's diagonal `LoopHyperConnection` on the official 16-physical $\to$ 24-virtual looped schedule (`6` begin + `4` core $\times$ `3` loops + `6` end, `window_pattern = "SSSL"`, `FFN 6016`, `+0.572%` FLOPs vs SSSL compute anchor) with 48 untied **Clean-CLB S=4** closed-loop Cayley $\mathrm{SO}(4)$ multi-stream residual transitions (`G = 24`, `S = 4`, `D_h = 64`, `rank_h = 24`, zero-copy 4-stream Walsh-Hadamard `xh` probe).

- **Pure residual discipline**: Shared attention and MLP weights across recurrent loops are untouched (`0` temporal convolutions, `0` n-gram tables, `0` cross-depth $x_0$ skips, `0` edits to shared backbone or optimizer code).
- **Pass-aware working memory without recurrent collapse**: Untied per-virtual-sublayer closed-loop Cayley $\mathrm{SO}(4)$ rotations ($\det = +1$), depth-bounded rational carry $\gamma \in (0.32, 1.075)$, and static scalar `[R, G, 4]` readouts ($R = 3$ on virtual Attention steps, $R = 1$ on virtual MLP steps) allow shared recurrent blocks to read and write orthogonal stream subspaces on every loop pass inside a single fused single-warp BF16 Triton kernel.
