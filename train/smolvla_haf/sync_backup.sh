#!/usr/bin/env bash
set -euo pipefail

LOCAL_DIR="/home/ubuntu/cs577/smolvla-camera"
REPO_DIR="/home/ubuntu/cs577/cs50700-robot-learning"
REMOTE_HOST="a100-cs577"
REMOTE_RUNS="/home/robot/cs577/smolvla-camera/runs_a100/"
LOCAL_RUNS="$LOCAL_DIR/runs_a100/"

mkdir -p "$LOCAL_RUNS"

echo "[backup] Pulling milestone weights, logs, and evaluations from $REMOTE_HOST (excluding training.pt.gz)..."
if ssh -o ConnectTimeout=5 "$REMOTE_HOST" true 2>/dev/null; then
  rsync -az --info=stats2 \
    --exclude='training.pt.gz' \
    --exclude='.step-*.tmp' \
    --exclude='train/step-[0-9]*' \
    --exclude='*.shard*.jsonl' \
    "$REMOTE_HOST:$REMOTE_RUNS" "$LOCAL_RUNS"
else
  echo "[backup] $REMOTE_HOST unreachable (lease expired); mirroring local $LOCAL_RUNS..."
fi

RESULTS_DIR="$REPO_DIR/train/smolvla_haf/results"
mkdir -p "$RESULTS_DIR"

echo "[backup] Mirroring compact JSON/JSONL/MD/LOG metrics and summaries into $RESULTS_DIR..."
rsync -az --prune-empty-dirs \
  --include='*/' \
  --exclude='*.shard*.jsonl' \
  --include='*.json' \
  --include='*.jsonl' \
  --include='*.md' \
  --include='*.log' \
  --exclude='*' \
  "$LOCAL_RUNS" "$RESULTS_DIR/"

for doc in HAF_VLA_IMPLEMENTATION_PLAN.md A100_EXPERIMENT_PLAN.md EXPERIMENT_RESULTS.md; do
  if [ -f "$LOCAL_DIR/$doc" ]; then
    cp "$LOCAL_DIR/$doc" "$REPO_DIR/train/smolvla_haf/$doc"
  fi
done

if [ "${1:-}" = "--push-git" ]; then
  echo "[backup] Committing and pushing compact results to origin/haf-smolvla..."
  cd "$REPO_DIR"
  git add train/smolvla_haf
  if ! git diff --cached --quiet; then
    git commit -m "results: sync A100 HAF-SmolVLA experiment artifacts"
    git push origin haf-smolvla
  else
    echo "[backup] No new git changes to commit."
  fi
fi

df -h /home/ubuntu | tail -n 1
