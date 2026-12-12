#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

python3 -m compileall -q \
  training/capture_one_person_expression.py \
  training/live_expression_test.py \
  training/train_ferplus_camera_finetune.py \
  training/train_ferplus_mobilenet.py \
  models/face_expression/host_baseline.py \
  models/face_expression/make_runtime_probe_model.py

bash -n models/face_expression/convert_models.sh

limit=$((20 * 1024 * 1024))
failed=0
while IFS= read -r -d '' path; do
  [[ -f "$path" ]] || continue
  size=$(stat -c '%s' "$path")
  if (( size > limit )); then
    echo "跟踪文件超过 20 MiB: $path ($size bytes)" >&2
    failed=1
  fi
done < <(git ls-files -z)

if (( failed )); then
  exit 1
fi

echo "仓库检查通过"

