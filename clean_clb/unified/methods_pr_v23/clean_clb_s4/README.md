# Clean-CLB S=4 (`clean_clb_s4`)

Pure-residual 4-stream closed-loop working memory via 2-stage hypercube Butterfly-Cayley $\mathrm{SO}(4)$ orthogonal stream rotations (`23L / FFN 6016`, `G = 24`, `S = 4`, `D_h = 64`, `rank_h = 56`, `+0.900%` FLOPs vs SSSL compute anchor).

- **Pure residual discipline**: Replaces only the additive residual connection (`0` temporal convolutions, `0` n-gram tables, `0` cross-depth $x_0$ skips, `0` edits to shared backbone or optimizer code).
- **Scale-free closed-loop Cayley $\mathrm{SO}(4)$ transition**: Unit-RMS sphere-normalized probes $(h_x, h_y)$ at isotropic $1/K_h$ variance (`K_h = 112`) combine with a 15-D scale-free geometric feature vector $\phi(X, Y)$ under rational ball caps ($C = 0.50$) to predict 6 Cayley $\mathrm{SO}(4)$ generators, depth-bounded asymmetric carry gates $\gamma \in (0.32, 1 + \min(0.08, 1.8/L))$, write weights, and static scalar readout perturbations ($R = 3$ for $(Q, K, V)$, $R = 1$ for MLP) inside a single fused single-warp BF16 Triton kernel with an exact pure-PyTorch reference path.
