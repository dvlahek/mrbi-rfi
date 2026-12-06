# ogbn-products replication (locked before real data evaluation)

2026-12-06. Separate experimental branch, no changes to Stage21 or main algorithms.
The objective is to replicate the arxiv RFI-graph versus equal-size Static-graph
result on a second real transductive graph. The original arxiv protocol determines
the primary comparison: Anderson05, 8 total implicit-map calls (9 SpMM for both
graph-context initializers), and online time to 1e-3 with cap80. All six
initializers and two solvers, budgets4/8/16/32, targets1e-2/1e-3, three timing
repeats and model seeds0/1/2 will be retained. No test-label-based selection.
This is a new graph, not an independent sample of graph nodes.

Use the official OGB products dataset (2,449,029 nodes, 61,859,140 undirected
edges before doubling and self-loops, 100 features, 47 classes), official
sales-rank split, width32 and rho=.95. This gives 78,368,928 equilibrium
coordinates. The same symmetric normalized operator, independently normalized
training-induced graph, ridge=.01, reference relative tolerance1e-6 and cap700,
initializer and controlled Anderson/Picard solver as in ignn_rfi.py are used.
The CPU CSR normalization is memory-efficient but must pass equivalence tests.
Models are trained from scratch automatically, using the authors' original
CAT-MWBP implicit adjoint and the same Adam/loss/initialization and tolerances.
For feasibility use a fixed 20 full-batch training epochs rather than arxiv200.
Best validation checkpoint is frozen before evaluation; no test labels used for
training or selecting models. This is a controlled replication of the
initialization comparison, not an OGB leaderboard or a claim of equal trained
classification accuracy to arxiv. No external pretrained products model required.

Smoke: 350 synthetic nodes, two epochs, CPU or CUDA, all six initializers,
two solvers, two budgets and two targets, one repeat. No external downloads.
Preflight: full graph, one training epoch, two primary methods, one fixed
budget8 and one target1e-3, Anderson05 only, one repeat, VALIDATION labels only.
Preflight is for environment/memory/runtime feasibility; no hyperparameter or
checkpoint choice based on its numerical results. Full mode starts fresh, uses
test labels only after fitting on the training-induced graph and freezing the
trained model. Preserve all failures and capped target outcomes. Do not select
favorable seeds or shrink the graph if full mode is infeasible.

Primary descriptive endpoints: paired reduction in relative residual (mean over
three model seeds), and online time at target1e-3 only when both methods attain
the target; retain all capped target outcomes and report their cost and success.
Also report all budgets, accuracy, calibration time/work, SpMM counts, full
reference accuracy/residual and peak CUDA allocated memory. No per-node
independence or confirmatory significance claims from three model seeds.
Report negative or incomplete outcome in supplement. No additional main-text
section; at most 1–2 sentences if informative, remain within 12 pages.
