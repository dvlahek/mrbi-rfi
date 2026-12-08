#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-smoke}"
case "$MODE" in smoke|pilot|full) ;; *) echo "Usage: $0 smoke|pilot|full"; exit 2;; esac
ASSETS="${IMAGENET_ASSETS:-$HOME/tpami-imagenet-assets}"
RUNS="${IMAGENET_RUNS:-$HOME/tpami-imagenet-runs}"
UPSTREAM="${TORCHDEQ_ROOT:-$ASSETS/torchdeq}"
CKPT="${IMAGENET_CHECKPOINT:-$ASSETS/mdeq_imagenet.pth}"
PREPARED="${IMAGENET_PREPARED_DATA:-$ASSETS/imagenet_hf_subset}"
PIN=4f6bd5fa66dd991cad74fcc847c88061764cf8db
SHA=5894904aebc1a9fef4123b58432f176475945b84783bb77a98e5bc5464e232b9
mkdir -p "$ASSETS" "$RUNS"
python -c 'import torch,torchvision; assert torch.cuda.is_available(), "CUDA unavailable; use existing NVIDIA PyTorch environment"; print(torch.__version__,torch.cuda.get_device_name(0))'
python -m pip install yacs torchprofile termcolor tensorboard pyyaml gdown huggingface_hub pyarrow
if [[ ! -d "$UPSTREAM/.git" ]]; then
    git clone --no-checkout https://github.com/locuslab/torchdeq.git "$UPSTREAM"
    git -C "$UPSTREAM" checkout --detach "$PIN"
fi
[[ "$(git -C "$UPSTREAM" rev-parse HEAD)" == "$PIN" ]] || { echo "Wrong TorchDEQ revision; set TORCHDEQ_ROOT to a clean pinned clone"; exit 2; }
if [[ ! -f "$CKPT" ]]; then
    mkdir -p "$(dirname "$CKPT")"
    if [[ -n "${IMAGENET_CHECKPOINT_FILE_ID:-}" ]]; then
        python -m gdown "$IMAGENET_CHECKPOINT_FILE_ID" -O "$CKPT"
    else
        CACHE="$ASSETS/upstream_checkpoints"
        mkdir -p "$CACHE"
        python -m gdown --folder 'https://drive.google.com/drive/folders/1vv9dkxO-wX4e47u8aQjC62wiYhEKSajA?usp=sharing' -O "$CACHE/"
        python - "$CACHE" "$CKPT" "$SHA" <<'PY'
import hashlib,shutil,sys
from pathlib import Path
src,dst,want=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
for p in src.rglob("*"):
    if p.is_file():
        with p.open("rb") as f:h=hashlib.file_digest(f,"sha256").hexdigest()
        if h==want:
            shutil.copy2(p,dst);break
else:raise SystemExit("Pinned ImageNet checkpoint not found in upstream folder")
PY
    fi
fi
printf '%s  %s\n' "$SHA" "$CKPT" | sha256sum -c -
DATA_ARGS=()
if [[ -n "${IMAGENET_DATA:-}" ]]; then
    DATA_ARGS+=(--data "$IMAGENET_DATA")
    if [[ -n "${IMAGENET_TRAIN_SUBSET:-}" ]]; then DATA_ARGS+=(--train-subset "$IMAGENET_TRAIN_SUBSET"); fi
else
    if [[ ! -f "$PREPARED/manifest.json" ]]; then
        python -c 'from huggingface_hub import get_token; assert get_token(), "Accept ImageNet terms and run hf auth login first"'
        if [[ -e "$PREPARED" ]]; then echo "Incomplete download at $PREPARED; move it aside or set IMAGENET_PREPARED_DATA to a new directory"; exit 2; fi
        python -u -m experiments.download_imagenet_hf_subset --out "$PREPARED"
    fi
    DATA_ARGS+=(--prepared-data "$PREPARED")
fi
python -m py_compile experiments/mdeq_imagenet_finetune.py experiments/download_imagenet_hf_subset.py
OUT="$RUNS/imagenet_ft_${MODE}_$(date +%Y%m%d_%H%M%S)"
ARGS=()
if [[ "$MODE" == "full" ]]; then ARGS+=(--steps "${STEPS:-1000}"); fi
python -u -m experiments.mdeq_imagenet_finetune --mode "$MODE" --device cuda \
  --upstream "$UPSTREAM" --checkpoint "$CKPT" --batch "${BATCH:-2}" \
  --out "$OUT" "${DATA_ARGS[@]}" "${ARGS[@]}" 2>&1 | tee "$OUT.log"
