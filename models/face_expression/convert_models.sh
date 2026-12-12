#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
ASCEND="${ASCEND_TOOLKIT_ROOT:?请设置 ASCEND_TOOLKIT_ROOT 为 CANN x86_64-linux 目录}"
ATC="${ATC_BIN:-$ASCEND/x86_64-linux/bin/atc}"
ATC_PYTHON_SITE="${ATC_PYTHON_SITE:-}"

if [[ ! -x "$ATC" ]]; then
  echo "找不到可执行的 ATC: $ATC" >&2
  exit 1
fi

export ASCEND_OPP_PATH="$ASCEND/opp"
export PATH="$ASCEND/compiler/ccec_compiler/bin:$ASCEND/x86_64-linux/ccec_compiler/bin:$ASCEND/x86_64-linux/bin:$ASCEND/compiler/bin:$ASCEND/opp/bin:$PATH"
export PYTHONPATH="${ATC_PYTHON_SITE:+$ATC_PYTHON_SITE:}$ASCEND/python/site-packages:$ASCEND/compiler/python:$ASCEND/compiler/python/site-packages:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$ASCEND/x86_64-linux/devlib:$ASCEND/x86_64-linux/lib64:$ASCEND/x86_64-linux/x86_64-linux/lib64:$ASCEND/x86_64-linux/atc/lib64:$ASCEND/compiler/lib64:$ASCEND/fwkacllib/lib64:${LD_LIBRARY_PATH:-}"

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

cp "$ROOT/source/face_detection_yunet_2023mar.onnx" "$tmpdir/face.onnx"
cp "$ROOT/source/facial_expression_mobilefacenet-clean.onnx" "$tmpdir/expression.onnx"
cp "$ROOT/op.cfg" "$tmpdir/face.cfg"
cp "$ROOT/expression_aipp.cfg" "$tmpdir/expression.cfg"

"$ATC" --framework=5 --model="$tmpdir/face.onnx" \
  --output="$tmpdir/face_detection_yunet-aipp" --soc_version=OPTG \
  --input_format=NCHW --input_shape="input:1,3,640,640" \
  --insert_op_conf="$tmpdir/face.cfg" --log=error

"$ATC" --framework=5 --model="$tmpdir/expression.onnx" \
  --output="$tmpdir/facial_expression_mobilefacenet-aipp" --soc_version=OPTG \
  --input_format=NCHW --input_shape="data:1,3,112,112" \
  --insert_op_conf="$tmpdir/expression.cfg" --log=error

cp "$tmpdir/face_detection_yunet-aipp.om" "$ROOT/converted/"
cp "$tmpdir/facial_expression_mobilefacenet-aipp.om" "$ROOT/converted/"
sha256sum "$ROOT/converted/"*.om
