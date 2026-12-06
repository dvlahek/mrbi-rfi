#!/usr/bin/env bash
set -euo pipefail
for seed in 0 1 2; do
  out="outputs/products_full_s${seed}"
  if [[ -d "$out" ]]; then
    python -c 'import json,sys; c=json.load(open(sys.argv[1])); assert c.get("completed") and c.get("all_methods_succeeded") and c.get("mode")=="full" and c.get("seed")==int(sys.argv[2])' "$out/config.json" "$seed" || { echo "Existing incomplete output: $out. Preserve and move it before retry."; exit 1; }
    echo "Already completed: $out"
    continue
  fi
  python -u -m experiments.ignn_products --mode full --device cuda --trust-ogb-cache --seed "$seed" --out "$out"
done
