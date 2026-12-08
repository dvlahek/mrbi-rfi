# Archived numerical results and verification

Original numerical records and analysis scripts for the revised MRBI/RFI study. No manuscripts, reviewer correspondence, datasets or upstream checkpoints are included. Historical result identifiers and paths are retained for auditability.

From the repository root, install the analysis dependencies and verify the archived numerical results:

```sh
python -m pip install numpy pandas scipy matplotlib torch
python results/revision/verify_all.py
```

This reconstructs archived statistics without model inference or training. Some scripts regenerate derived tables in place. Exact neural-model reruns additionally require the original upstream checkpoints and, where specified, fitted artifacts.

| Study | Directory |
|---|---|
| Dense MRBI and guided restart | `mrbi_extensions/` |
| Matched residual evaluation | `adaptive_query/` |
| Directional correction | `directional/` |
| ImageNet paired comparisons | `imagenet_paired/` |
| Fixed-budget multistart | `multistart/` |
| Original calibration reuse | `persistence/` |
| Extended reuse and fine-tuning | `stage54/` |

The extended reuse verification excludes the interrupted seed-4 run and uses the completed seed-4 and seed-5 runs. The original experiment records remain unchanged. For exact experiment settings, consult the repository-level reproduction guide and individual protocols.

## Existing reconstruction notes


The CSV files accompany the manuscript and supplementary material. They provide fixed-budget and time-to-target comparisons, calibration costs, statistical contrast summaries, dense-model studies, graph results by model and repetition, and training results by seed and epoch. The numerical results are unchanged. Some method identifiers in the CSVs are compact keys: `conv_pilot` and `hyper_pilot` denote the 1,024-step adapted initializer and solver, respectively; `conv_initializer` and `hyperdeq_adapted` denote the 4,000-step configuration. `historical` denotes the MRBI arm of the resource-matched comparison. These identifiers are mapped to descriptive labels in the manuscript.

The `calibration_cost_verified.csv` and `scalar_calibration_cost_verified.csv` files give cumulative costs derived from the recorded fit components. The numerical values of the original fit records are retained, but the original configuration files are not included here. The archive contains aggregate summaries and individual observations for the archived paired comparisons. It supports the numerical checks listed above and the reconstruction of table fragments and plots. Independent model inference and training additionally require the original upstream checkpoints and any fitted initializer tensors specified in the experiment protocols. The experiment code and artifact requirements are documented at https://github.com/dvlahek/mrbi-rfi.

## Reconstruct exhibits

From a copy of this directory, install NumPy, pandas and Matplotlib, then run:

```sh
python build_supplement.py
python build_additional_tables.py
python build_color_figures.py
```

The scripts generate table fragments and vector figures in the working directory. The supplied manuscript and supplement already contain their final tables and figures and compile independently of these scripts. The scripts do not run model inference or training. The original source records and artifact identifiers are retained by the authors for traceability.

## ogbn-products
The full evaluation, calibration, training and configuration records are in `products_eval_all.csv`, `products_calibration_all.csv`, `products_training_all.csv` and `products_configs.json`. The accompanying `summarize_products.py` aggregates all three seeds using within-model medians of the three timing repetitions. No per-node significance tests are performed. The trained checkpoint hashes are preserved in the configuration records.

Run `python summarize_products.py` to reproduce the tabulated summaries and `python build_products_figure.py` to regenerate the supplementary ogbn-products figure (pandas and matplotlib required).

## Fixed-budget CIFAR-10 multistart (Section S13)
`multistart/` contains the complete 45,000-row `eval.csv`, original `config.json`, calibration grid, per-image data, summary, comparisons, locked protocol, and summarization script. Run `python multistart/summarize_multistart.py multistart` from `results/revision` to reconstruct all summaries and the standalone figure. The main figure script uses `multistart/summary.csv` to add both restart strategies. The deterministic method residuals are exactly identical to the existing main-cohort summary.
