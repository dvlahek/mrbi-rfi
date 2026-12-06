#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-preflight}"
if [[ "$mode" != preflight && "$mode" != full ]]; then echo 'Usage: bash scripts/run_multistart.sh [preflight|full] [additional arguments]' >&2; exit 2; fi
if [[ $# -gt 0 ]]; then shift; fi
upstream="${TORCHDEQ_ROOT:-../torchdeq-reference}"
checkpoint="${MDEQ_CHECKPOINT:-$HOME/Downloads/mdeq_cifar.pth}"
predictors="${MDEQ_PREDICTORS:-outputs/mdeq_learned/predictors.pt}"
feedback="${MDEQ_FEEDBACK:-outputs/mdeq_feedback/feedback.pt}"
out="${MULTISTART_OUT:-outputs/mdeq_multistart_${mode}}"
if [[ ! -d "$upstream/.git" ]]; then
  git clone https://github.com/locuslab/torchdeq.git "$upstream"
  git -C "$upstream" checkout --detach 4f6bd5fa66dd991cad74fcc847c88061764cf8db
fi
for f in "$checkpoint" "$predictors" "$feedback" "$(dirname "$predictors")/config.json" "$(dirname "$feedback")/config.json"; do
  if [[ ! -f "$f" ]]; then echo "Missing exact original artifact: $f (see configs/mdeq_multistart_protocol.md and README_MULTISTART.md)" >&2; exit 1; fi
done
python -m pytest -q tests/test_mdeq_multistart.py
if [[ "$mode" == full ]]; then
  pre="${MULTISTART_PREFLIGHT:-outputs/mdeq_multistart_preflight}/config.json"
  python - "$pre" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);c=json.loads(p.read_text())
assert c['mode']=='preflight' and c['completed'] and c['calibration_frozen'], 'Run preflight first'
PY
fi
python -u -m experiments.mdeq_multistart --mode "$mode" --upstream "$upstream" --checkpoint "$checkpoint" --predictors "$predictors" --feedback "$feedback" --out "$out" "$@"
python results/summarize_multistart.py "$out"
