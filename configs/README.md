# Experiment settings

The settings below refer to the experiments reported in the study. Each experimental program records its parameters, sample indices and model identifiers in the corresponding output directory. The fitted artifacts and the original output configurations are not included in this repository.

## Dense equilibrium models

```sh
python -m experiments.weight_initialization
python -m experiments.historical_multistart_matched
python -m experiments.dense_mrbi_reduction
```

These programs use latent dimension 24 and matrix seeds 0 to 4. In the weight initialization study, Gaussian, orthogonal and GOE matrices are evaluated at scales 0.3, 0.7, 1.0 and 1.6. Each matrix is evaluated on 32 inputs, and 128 inputs are used for fitting the learned initializers. The data split uses seed 41591. The multistart comparison uses the Gaussian 1.6 and GOE 1.0 settings and caps residual evaluations or both residual and Jacobian evaluations. The dense scale experiment uses a separate development subset and maximum counts of 40, 80 and 160 residual evaluations.

The trained MNIST experiment uses a recurrent-gain schedule and 64 latent coordinates.

```sh
python -m experiments.mnist_gain_study --device cuda
python -m experiments.historical_cost --checkpoint outputs/mnist_gain_study/model_epoch5.pt
```

## Pretrained MDEQs

Obtain the upstream implementation at the following revision.

```sh
git clone https://github.com/locuslab/torchdeq.git ../torchdeq-reference
git -C ../torchdeq-reference checkout --detach 4f6bd5fa66dd991cad74fcc847c88061764cf8db
```

Download the CIFAR-10 large and ImageNet MDEQ checkpoints from the [upstream MDEQ documentation](https://github.com/locuslab/torchdeq/tree/4f6bd5fa66dd991cad74fcc847c88061764cf8db/deq-zoo/mdeq). The checkpoint files are expected at `~/Downloads/mdeq_cifar.pth` and `~/Downloads/mdeq_imagenet.pth` by default. Alternatively, specify `--checkpoint`. ImageNet requires the ILSVRC2012 data and devkit. CIFAR-10 is obtained through torchvision.

The CIFAR-10 predictors are fitted on permutation positions 128:384 of the training set (seed 41591). Ridge regularization is 0.01 and reference Broyden solves use at most 80 iterations. The following commands fit the predictors and the residual corrections. The intermediate programs also generate the configuration files used by subsequent comparisons.

```sh
python -m experiments.mdeq_learned --device cuda
python -m experiments.mdeq_history --device cuda
python -m experiments.mdeq_localized --device cuda
python -m experiments.mdeq_transport --device cuda
python -m experiments.mdeq_feedback --device cuda
```

For exact confirmation of the reported results, the following original files must be present in their respective output directories.

| File | SHA-256 |
| --- | --- |
| CIFAR-10 checkpoint | `cff69de89dc86af6e504fc415d52204c7635e6beec8034fb91bcf155438c3aa1` |
| `outputs/mdeq_learned/predictors.pt` | `71ec78fbede6ebf9222750d171a1cb4c9357e1d864aef2f366cae45064611c15` |
| `outputs/mdeq_feedback/feedback.pt` | `00f00f6740a2a7b20a8ac717ef065f33f97ea5524770f613166f31f5f94597d2` |
| `outputs/mdeq_confirm_test/matched_local.pt` | `4e928fb73a832af609d6ed090f085d0dcaf79fe373ed071137fc4ad504e9bbcc` |
| `outputs/mdeq_hyper/hyper.pt` | `1f9bcc5d3dbf83e8e8b081638d828b0c9d7fef3d39d66d71a53abd28db607515` |
| `outputs/mdeq_hyper_stronger/hyper.pt` | `3402dbb2b4ea9a6bb1c028577d3c009bc4eae2e37b7fe2b266094dce71122e5c` |
| ImageNet checkpoint | `5894904aebc1a9fef4123b58432f176475945b84783bb77a98e5bc5464e232b9` |

The associated `config.json` files must accompany the fitted tensors. The fixed-artifact checks intentionally reject a different fitted model, even if it is produced using the same parameters. Refitting on another machine need not produce byte-identical tensors.

The CIFAR-10 test permutation uses seed 97153. The first 1,000 images form the main comparison; positions 1000:1256 form the time-to-target subset, 1512:2512 the learned-solver comparison, and 5536:6048 the scalar comparison. The following are the original experiment commands (the confirmation scripts require the files described above, and output directories must be new).

```sh
python -m experiments.mdeq_confirm --device cuda --split test --limit 1000 --batch 8 --out outputs/mdeq_confirm_test
python -m experiments.mdeq_target --device cuda --limit 256 --batch 8 --repeats 3
python -m experiments.mdeq_hyper --device cuda --steps 1024
python -m experiments.mdeq_hyper_stronger --device cuda --steps 4000
python -m experiments.mdeq_hyper_confirm --device cuda --batch 8
python -m experiments.mdeq_scalar_confirm --device cuda
```

The HyperDEQ implementations are adaptations with learned initialization and solver updates on the frozen MDEQ, not the original authors' implementation.

For the perturbation-scale study, the calibration sizes are 8, 32 and 256, and the development subset uses training permutation positions 12544:12672. The amplitudes are 0.25, 0.5 and 1.0 times the norm of the reference correction. The single-scale RMS control uses their root mean square. The preceding development experiments generate disjoint-subset configuration files used by the final program.

```sh
python -m experiments.mdeq_amrbi --device cuda
python -m experiments.mdeq_amrbi_aligned --device cuda
python -m experiments.mdeq_mrbi_online --device cuda
python -m experiments.mdeq_amrbi_path --device cuda
python -m experiments.mdeq_mrbi_rf --device cuda
```

On ImageNet, the permutation of validation images uses seed 97154. Positions 0:1000 are used for the backbone baseline, 1000:1256 for calibration without labels and 2000:3000 for the reported comparison. The reference Broyden limit is 120.

```sh
python -m experiments.mdeq_imagenet --stage baseline --data /path/to/imagenet --device cuda --batch 2
python -m experiments.mdeq_imagenet --stage experiment --data /path/to/imagenet --device cuda --batch 2 --fit-split val
```

The reported online NFE includes initialization and the independent final residual evaluation. A relative residual of at most 0.001 defines numerical success in the fixed-budget MDEQ comparisons. Dense experiments use an absolute residual tolerance of 1e-8.

## Implicit graph networks

The ogbn-arxiv experiment uses three width-32, rho=0.95 models trained for 200 epochs, with checkpoints included in `artifacts/ogbn-arxiv/seed0` through `seed2`. The original training source, original license, training histories and configuration manifests are supplied with the repository. The identifiers below refer to the unchanged checkpoint bytes.

| Training seed | Checkpoint Git blob identifier |
| --- | --- |
| 0 | `3333089d84d902be54cd826397c9b84a4648bf66` |
| 1 | `56ef4dd5b1b5605236277a3c21e0fef85f8273e5` |
| 2 | `971f0afbbd27fc913e48ee2d014f2fc422ce1c63` |

The files are in `artifacts/ogbn-arxiv/seed0/trained_model.pt` and the corresponding directories for seeds 1 and 2. The program checks the checkpoint identity. OGB downloads ogbn-arxiv to the specified data directory if needed. The trust flag should be used only with a trusted official OGB dataset cache. The architecture is a controlled contractive graph equilibrium model, not the original IGNN-Solver implementation.

The correction is fitted on the independently normalized training-induced graph (90,941 nodes), with reference residual tolerance 1e-6 and cap 700. No validation or test labels are used for fitting. The full graph comprises 169,343 nodes, with 5,418,976 equilibrium coordinates. Both Picard and guarded Anderson05 are evaluated at budgets 4, 8, 16 and 32. The time-to-target comparisons use relative tolerances 0.01 and 0.001, with cap 80. The evaluation counts include initialization and the final check. Additional sparse adjacency multiplications and calibration are reported separately.

```sh
for s in 0 1 2; do
  python -m experiments.ignn_rfi \
    --checkpoint "artifacts/ogbn-arxiv/seed${s}/trained_model.pt" \
    --data-root data/ogb --out "outputs/ignn_test_s${s}" \
    --device cuda --trust-ogb-cache --budgets 4 8 16 32 \
    --repeats 3 --seed "$s" --evaluate-test
done
```

These are the final test-label settings. The preceding development runs used validation labels, one timing repeat and the same four budgets. The budget of eight evaluations with Anderson05 and the tolerance of 0.001 were selected from development before the test-label evaluation. The numerical residual is evaluated on the same full graph in both cases. The timings are synchronized, and the three repetitions do not constitute independent models.

## ogbn-products

The second-graph experiment uses the [fixed protocol](ogbn_products_protocol.md). It requires a CUDA-enabled PyTorch environment and the official OGB dataset. Width 32, rho 0.95, 20 epochs, seeds 0–2. The program automatically trains from scratch and fits the initializers without requiring any external model checkpoint. The reported runs used NVIDIA GB10 with the NVIDIA PyTorch 26.03 container. Use fresh output directories.

```sh
python -m pip install -r requirements-products.txt
python -m pytest -q tests/test_ignn_products.py tests/test_ignn_rfi.py
python -m experiments.ignn_products --mode smoke --device cpu --out outputs/products_smoke
python -m experiments.ignn_products --mode preflight --device cuda --trust-ogb-cache --out outputs/products_preflight
bash scripts/run_products_full.sh
```

The trust flag is only for the official OGB cache in a trusted directory. Full runs retain all six initializers, both solvers, four fixed budgets and two target tolerances with three timing repeats. The primary comparison is Anderson05 at eight evaluations and time to relative tolerance 0.001. Aggregate timing within each model by the median of the three repeats. Report paired percentage reductions across the three models; do not treat repetitions or individual nodes as independent model samples. The original output artifacts are included under `artifacts/ogbn-products/seed0` through `seed2`. The recorded checkpoints and fitted coefficients are supplied unchanged; the run commands above retrain and refit the models, rather than loading these artifacts. To reconstruct the reported numerical summaries without a GPU, run `python results/summarize_products.py`.

## MDEQ training

The CIFAR-10 large architecture is obtained from the pinned TorchDEQ revision given above. The five training variants start from randomly initialized network parameters, use two common zero-initialized warm-up epochs and continue for three epochs. The optimizer state and warm-up parameters are restored for each method. The split uses seed 70439, with 4,096 optimizer inputs, 64 calibration inputs and 512 validation inputs, all disjoint subsets of the official training partition. No official test images are accessed. All trainable parameters are updated, with normalization running statistics fixed during continuation. The batch size is eight, the continuation target is 0.01 and the solver cap is 32. Calibration is repeated at continuation epochs 1 and 3. Five phantom steps use damping 0.7. AdamW uses learning rate 3e-4 and weight decay 1e-4, with gradient clipping at one.

```sh
for s in 1 2 3 4 5; do
  python -m experiments.mdeq_warmup_training --device cuda --seed "$s" \
    --out "outputs/mdeq_warmup_s${s}"
done
```

The program records the shared warm-up costs, solver and calibration evaluations, additional tracked evaluations, final checks and common-readout validation results. The common validation solver has a budget of 80 evaluations. The timings exclude validation and checkpoint writes. A laptop sleep interruption affected the recorded zero-initialization duration in seed 4, and the recorded value is retained in the results.

The preceding pretrained fine-tuning experiments use 1,024 optimizer inputs, 64 calibration inputs, 256 validation inputs and two epochs. Their calibration-inclusive evaluation counts did not improve over zero initialization. The first run uses a fixed budget of 18 evaluations and the second uses a target of 0.01 with the same cap.

```sh
python -m experiments.mdeq_training --device cuda --out outputs/mdeq_finetune_fixed
python -m experiments.mdeq_training --device cuda --target 0.01 --out outputs/mdeq_finetune_target
```

The fine-tuning programs require the pinned CIFAR-10 checkpoint. Run each experiment in a new output directory. Do not execute simultaneous experiments on the same GPU when measuring time.
