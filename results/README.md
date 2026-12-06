# Numerical results

The CSV files give the aggregate values used in the study. Residuals are averaged over inputs. Columns `correct` and `success_rel` contain proportions, whereas columns ending in `_percent` contain percentages.

| Files | Experiment |
| --- | --- |
| `cifar_summary.csv`, `imagenet_summary.csv` | Fixed-budget MDEQ comparisons (1,000 inputs each) |
| `supplement_hyper_all.csv` | Learned-solver comparison (1,000 CIFAR-10 inputs) |
| `scalar_summary.csv` | Scalar feedback and four input conditions (512 CIFAR-10 inputs) |
| `target_summary.csv`, `target_image_success.csv` | Time and NFE to specified residual tolerances (256 CIFAR-10 inputs) |
| `historical_audit_summary.csv`, `mnist_historical_summary.csv` | MRBI and multistart comparisons and full solver-region costs |
| `weight_grid_summary.csv`, `weight_eligible_summary.csv` | Weight initialization and comparisons on common eligible cases |
| `dense_budget_summary.csv` | Dense development experiment |
| `mdeq_scale_summary.csv`, `scale_moment_summary.csv`, `scale_fit_costs.csv` | Perturbation-scale experiments |
| `paired_controls_holm.csv` | Recorded paired residual comparisons and Holm-adjusted p-values |
| `calibration_components.csv`, `calibration_cost_verified.csv`, `scalar_calibration_cost_verified.csv` | Measured fitting costs |
| `fixed_budget_timing_reported.csv` | Available fixed-budget batch timings |

In the learned-solver comparison, `hyperdeq_adapted`, `hyper_pilot` and `feedback_hyper` use a learned controller. The remaining methods use Anderson05. In the weight initialization experiment, the comparison of learned methods uses only the matrices with sufficient reference solutions.

The data include summaries previously computed from individual observations and numerical values transcribed from the recorded experiments and calibration configurations. The complete individual image observations and original image fitting configuration files are not included. The paired test statistics cannot be recalculated from aggregate means alone. The fixed-budget timing file contains available measured cells, not every possible method and budget.

## Graph and training experiments

| File | Description |
| --- | --- |
| `ignn_primary.csv` | All six initializers, three model seeds, Anderson05 fixed budget 8 and target 0.001. Numerical values averaged over the three repeats, with median online seconds within each seed. |
| `ignn_accuracy_budget4.csv` | Test accuracy at Anderson05 budget 4, averaged over repeats for each model. |
| `ignn_calibration.csv` | Fitting costs and fitted coefficient counts for the three graph models. |
| `mdeq_training_final.csv` | All five methods and five seeds. Final common-readout accuracy and total evaluations and times. |

The new CSV values are derived from the recorded final graph test runs and random-weight MDEQ training runs, with decimal values rounded to ten significant digits. The graph fixed-budget rows have no target. The target rows have a maximum budget of 80. The reported graph reduction is the mean of the three paired percentage reductions, not the ratio of pooled means. Online graph timings exclude calibration. The fit time includes induced-graph preparation. Graph calibration calls are on a smaller graph and should not be added directly to full-graph map counts.

The training continuation counts include calibration and the additional evaluations used for phantom gradients and final checks. Overall counts include the shared warm-up. The zero-initialization duration for seed 4 includes an interruption due to laptop sleep. It is retained without modification. These timing data do not establish training acceleration. The full final graph-level records for ogbn-arxiv are included in `ignn_test_all.csv` and `ignn_calibration_all.csv`; the random-weight training records by model seed, method and continuation epoch are in `mdeq_training_all.csv`. Individual image predictions, per-input residuals and per-batch training logs are not included.

## ogbn-products

The complete original per-model files are under `../artifacts/ogbn-products/seed0` through `seed2`. The combined files `products_eval_all.csv` (648 rows), `products_calibration_all.csv` (18 rows), `products_training_all.csv` (60 rows) and `products_configs.json` contain all three final test runs. Run `python results/summarize_products.py` to reconstruct the numerical summaries and `python results/build_products_figure.py` to regenerate the supplementary plot. Numerical endpoints are aggregated within each model over the timing repeats, followed by aggregation across models. No per-node significance claims are made. The primary comparisons were fixed before evaluation; see `configs/ogbn_products_protocol.md`.

The `supplement_cifar_all.csv`, `supplement_imagenet_all.csv`, `supplement_target_all.csv` and `hyper_summary.csv` files include the additional reported image comparison tables. The `paired_controls.csv` file records paired effect summaries, not individual observations.
