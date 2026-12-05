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
