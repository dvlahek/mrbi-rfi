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

The data include summaries previously computed from individual observations and numerical values transcribed from the recorded experiments and calibration configurations. The complete individual observations and original configuration files are not included. The paired test statistics cannot be recalculated from aggregate means alone. The fixed-budget timing file contains available measured cells, not every possible method and budget.
