# ImageNet end-to-end fine-tuning, prospective protocol (R1 W3/B2)

Stage 51/52 remain separate. This experiment targets large-model training, not a full from-scratch ImageNet training claim.

## Primary experiment
- Official pinned pretrained 224x224 ImageNet MDEQ, 188160 equilibrium coordinates per image; exact checkpoint SHA and TorchDEQ revision required.
- Matched zero, Learned2, pointwise RFI (adaptive_residual_local). Both learned arms use two map calls and matched fitted scalar parameter count. Separate calibration on the same 64 official train images; reference cap 120, rr<=.001, coverage >=80%, ridge .01. Freeze calibration during training; measure each arm's actual calibration time/calls.
- Full: seeds 1,2, same pretrained anchor, independent data order; identical ordered training IDs across arms of each seed. Default 1000 optimizer steps per arm/seed, batch 2. Fix batch and even step count based on pilot computational feasibility before full results; no repeats within a trajectory. Continuation seeds are not independently pretrained networks.
- All weights trainable; eval-mode BN statistics fixed; same deterministic resize/center crop and normalization. AdamW lr 1e-5, weight decay 1e-4, gradient clipping 1; Anderson05 cap 32 including initialization/final check, target .01; five differentiable phantom-gradient updates, damping .7; gradients checked in encoder, equilibrium stage, classifier.
- Common validation on 512 held-out official validation images, zero initialization and 80 fixed calls at anchor/midpoint/final. Report top-1/top-5, cross entropy, residual, training trajectory. Accuracy comparisons descriptive, not a formal noninferiority proof.
- Primary numerical endpoints: cumulative training forward map-sample calls and total forward map-sample calls including initial calibration. Compare RFI separately to Learned2 and zero, report both seeds. Report target attainment, loss, accuracy, implicit parameter drift, measured training step time (forward/backward/optimizer and data delivery), calibration time and peak allocated/reserved memory. Validation/checkpoint writes excluded from training time; map calls do not measure backward FLOPs. Strong efficiency claim only if RFI has lower cost on both seeds and comparable target attainment and common validation quality (flag >2 pp decrease in top-1 or target attainment as adverse); NFE alone is not wall-time superiority. No pooled significance across images or steps as independent training runs.
- Supporting persistence on the common Zero trajectory: separately fit Learned2, static-residual-local and RFI at anchor and final checkpoint on the same train fit images. Evaluate stale/fresh on the identical final model at fixed 10 calls and target .01/cap 40. Report stale RFI vs both stale comparators, fresh counterparts, and stale/fresh aging. Diagnostic, not primary R1 endpoint.
- Smoke: 2 steps/arm, 8 fit/validation images, seed 1, no persistence. Pilot: 50 steps/arm, 16 fit/32 validation images, seed 1, includes persistence. Not full evidence.

## Data preparation on remote Spark
Default remote mode uses authorized HF ILSVRC/imagenet-1k parquet range reads to prepare 10000 official train and 2048 official validation images. Fixed shard-stratified sampling, fixed row-group and row seeds, pinned dataset revision, canonical class index, train filename/WNID verification, validation filenames, raw image hashes, disjoint splits and manifest. Class coverage is reported. This is a limited-data fine-tune, NOT full-dataset training; do not describe the subset as a representative uniform ImageNet sample. Calibration and training indices disjoint. The validation cohort is a deterministic subset of the separately sampled validation pool. Full official extracted ImageNet data or a locally exported verified train subset plus complete official validation are alternative inputs, but must be selected before full runs; do not choose based on favorable outcomes. Do not mix the protocols across arms. No validation training and no ImageNet redistribution in public repo.

Accept the ImageNet terms at https://huggingface.co/datasets/ILSVRC/imagenet-1k and authenticate on Spark with a read token (hf auth login). Do not store credentials in Git, command logs or manifests. The launcher fetches the pinned TorchDEQ repository and public upstream checkpoint folder, verifies exact SHA, then downloads official subsets. Remote range reading can still transfer more bytes than the saved subset. If the checkpoint folder is unavailable, supply the existing exact checkpoint or verified Google Drive file ID. If data access/filename/mapping checks fail, stop rather than silently switch datasets.

## Launch inside existing CUDA-enabled NVIDIA PyTorch environment
    git clone --branch validation/imagenet-end-to-end https://github.com/dvlahek/mrbi-rfi.git mrbi-imagenet-ft
    cd mrbi-imagenet-ft
    python -m pip install huggingface_hub
    hf auth login
    bash scripts/run_imagenet_finetune.sh smoke
    bash scripts/run_imagenet_finetune.sh pilot
    BATCH=2 STEPS=1000 bash scripts/run_imagenet_finetune.sh full

Run pilot and inspect before full. Do not reinstall torch/torchvision. Run one timed experiment per GPU. Outputs default to ~/tpami-imagenet-runs, assets to ~/tpami-imagenet-assets; both overrideable. ZIP contains numerical records, excludes checkpoints and dataset bytes. If running inside a container, mount persistent storage and keep the auth token private. No GitHub Actions. No CUDA execution has been verified by the authoring assistant.
