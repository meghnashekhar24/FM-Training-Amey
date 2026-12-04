#!/usr/bin/env bash
# Full pipeline: intake -> validate -> tokenize -> pretrain -> embed -> evaluate.
# NOW is the fixed clock; 2027-10-01 is the leak-free cut-off version (12-month window after it).
# Run inside tmux. Code/data on the root disk survive a stop; everything under $W is ephemeral.
set -euo pipefail
NOW=${NOW:-2027-10-01}
TAG=${TAG:-cut}
W=${W:-/opt/dlami/nvme/$USER}
RAW=${RAW:-$HOME/project/raw}
MAP=${MAP:-$HOME/project/mapping.yaml}
HERE=$(cd "$(dirname "$0")" && pwd)
source "$W/pq-env/bin/activate"
export TMPDIR=$W/tmp W; mkdir -p "$TMPDIR" "$W/logs" "$HOME/project/backup"

# Intake: our own converter (intake.py + mapping.yaml). mapping_pragmatiq_intake.yaml holds the
# same decisions for the pragmatiq-intake fork (`pragmatiq intake run`), if you switch to it.
python "$HERE/intake.py" check "$RAW" --mapping "$MAP" --now "$NOW" --out "$W/quality_report_$TAG.json"
python "$HERE/intake.py" run   "$RAW" --mapping "$MAP" --now "$NOW" --out "$W/intake_$TAG"
pragmatiq validate "$W/intake_$TAG"
pragmatiq tokenize "$W/intake_$TAG" --out "$W/tokenized_$TAG" --n-workers 4
python "$HERE/validate_tokenized.py" "$W/tokenized_$TAG" --latest 2028-12-31
pragmatiq pretrain "$W/tokenized_$TAG" --name "run_$TAG" --model-size small --config auto --runs-root "$W/runs"
pragmatiq embed "$W/tokenized_$TAG" --run "$W/runs/run_$TAG" --out "$W/embeddings_$TAG.parquet"
python "$HERE/downstream_cut.py" --cut "$NOW" --tag "$TAG" --seeds 0,1,2,3,4
pragmatiq probe "$W/tokenized_$TAG" --run "$W/runs/run_$TAG" --label "$W/labels/default_12m.parquet" --probe-model logistic

cp -r "$W/runs/run_$TAG" "$W/embeddings_$TAG.parquet" "$W/labels_$TAG.parquet" "$W/oof_scores_$TAG.parquet" \
      "$W/downstream_${TAG}_results.json" "$W/intake_$TAG/output_report.json" "$HOME/project/backup/" 
