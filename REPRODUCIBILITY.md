# Reproduction guide

Run the commands from the repository root. Start with `python -m pip install -r requirements.txt` and `python -m pytest -q`. See [the main settings](configs/README.md) for upstream models, model checkpoints and data preparation. Use the TorchDEQ revision specified in the experiment settings rather than the latest upstream version.

| Experiment | Protocol | Runner |
|---|---|---|
| Dense MRBI recheck | [settings](configs/mrbi_extreme_recheck_protocol.md) | [runner](experiments/mrbi_extreme_recheck.py) |
| Analytic gradients and candidate geometry | [E1](configs/mrbi_ag_protocol.md), [E2](configs/mrbi_ag_e2_protocol.md) | [E1](experiments/mrbi_ag_e1.py), [E2](experiments/mrbi_ag_e2.py) |
| Guided restart | [settings](configs/mrbi_gr_protocol.md) | [runner](experiments/mrbi_gr_e3.py) |
| Fixed-budget multistart | [settings](configs/mdeq_multistart_protocol.md) | [runner](experiments/mdeq_multistart.py) |
| Directional correction | [settings and commands](README_DIRECTIONAL.md) | [image](experiments/mdeq_directional.py), [graph](experiments/graph_directional.py) |
| Matched evaluation locations | [cross-resolution](configs/rfi_adaptive_query_protocol.md), [pointwise](configs/rfi_pointwise_query_protocol.md) | [cross-resolution](experiments/rfi_adaptive_query.py), [pointwise](experiments/rfi_pointwise_query.py) |
| Calibration reuse | [original](configs/rfi_calibration_persistence_protocol.md), [extended](configs/rfi_persistence_suite_protocol.md) | [original](experiments/rfi_calibration_persistence.py), [extended](experiments/rfi_persistence_suite.py) |
| ImageNet fine-tuning | [settings](configs/imagenet_finetune_protocol.md) | [runner](experiments/mdeq_imagenet_finetune.py) |
| ogbn-products | [settings](configs/ogbn_products_protocol.md) | [runner](experiments/ignn_products.py) |

## Numerical verification and exact reruns

The [results directory](results/) contains selected numerical summaries and analysis scripts. The matched-location comparisons and ImageNet fine-tuning summaries from the revision are provided in [revision_primary.csv](results/revision_primary.csv) and [revision_finetuning.csv](results/revision_finetuning.csv). Their aggregate arithmetic can be inspected with `python results/check_revision_summaries.py`. This does not independently reconstruct the paired confidence intervals. The [archived revision results](results/revision/) include individual observations for the archived paired comparisons, original configurations, selected fitted coefficients and verification scripts. Follow the [archive guide](results/revision/README.md) to install the analysis dependencies, then run:

```sh
python results/revision/verify_all.py
```

This executes the archived numerical checks and reconstructions without GPU inference or training. Some scripts regenerate derived tables in place. Aggregate-only summaries cannot independently reconstruct paired statistics where individual observations are unavailable.

Exact neural-model reruns require the upstream checkpoints and, where specified, the originally fitted initializer or controller tensors. Refer to the individual protocols for data splits, seeds, reference tolerances, solver budgets, artifact requirements and hardware. Keep calibration and online cost separate and include unsuccessful solves. The graph and training programs that fit their own coefficients can be executed independently of the original fitted image-model tensors.

The consolidated source retains the original experimental implementations. The ImageNet fine-tuning runner is taken from the ImageNet validation branch, the extended calibration-reuse runner and image helper from the later persistence-suite branch, and the MRBI extensions from the guided-restart branch. The original validation branches and their histories remain available.
