# Face detection + expression classification models

This directory is intentionally separate from the existing YOLO model directory.
The current selected deployment pair is:

- Face detector: OpenCV Zoo YuNet `face_detection_yunet_2023mar.onnx`, fixed
  input `1,3,640,640`, with five facial landmarks in its outputs. The original
  YOLOv8-Face candidate remains available, but it has no landmarks, so YuNet is
  selected for the aligned expression pipeline.
- Expression classifier: OpenCV Zoo MobileFaceNet, FP32 ONNX, input
  `data:1,3,112,112`, output `label:1,7`.

Both deployment `.om` files contain static AIPP. The detector accepts a
`640x640 NV12` buffer and the expression model accepts a `112x112 NV12` aligned
face crop. AIPP converts NV12 to the model's 3-channel input. The expression
AIPP swaps R/B and applies `(pixel/255 - 0.5) / 0.5`, matching the OpenCV Zoo
reference.

FERPlus was also downloaded and checked, but its original graph contains weight
names in the graph input list and its cleaned graph still fails this ATC on the
current OPTG operator/compiler path. It is retained as a rejected baseline, not
as a deployable model.

## Verified artifacts

| Artifact | Status | SHA256 |
|---|---|---|
| `source/yolov8n-face-lindevs.pt` | downloaded official weight | `b038ca653b503453a94f6e12d76feca6840b2a97d7a1322b4498c5e922f29832` |
| `source/yolov8n-face-lindevs.onnx` | re-exported opset 12 | `265257aba6188a3927fc70a3f4b559b7f7616b36fd6e3551613f274e6adc841d` |
| `converted/yolov8n-face-lindevs.om` | ATC conversion succeeded | `276d14972d2d3a7ea61e2010cbe50c95c70183a8cc9cf794a6e65a0e367b833c` |
| `source/face_detection_yunet_2023mar.onnx` | OpenCV Zoo detector with five landmarks | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `converted/face_detection_yunet-aipp.om` | ATC conversion; detector AIPP uses 0..255 input as required by YuNet | `f924fd78229fffac64171b1b2be7f5ec1a5e0c717cc389c8b1ba5e18889b14b7` |
| `source/facial_expression_recognition_mobilefacenet_2022july.onnx` | downloaded OpenCV Zoo FP32 model | `4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9` |
| `source/facial_expression_mobilefacenet-clean.onnx` | initializers removed from graph inputs | `3b621f986f06e3c261bde6840d404b867545947dc91735e4c318c58dc86a47f1` |
| `converted/facial_expression_mobilefacenet.om` | plain NCHW OM; loads but does not execute on this runtime | `5795751a745636c6084cfbdfe69cc77696de2e630391e96bbe54146d0403c6f6` |
| `converted/facial_expression_mobilefacenet-aipp.om` | ATC conversion; U8 AIPP implements `(pixel/255 - 0.5) / 0.5` | `bb968a9dcacac5cbba10d2f07a25e79a93ffb8932e00ba79138a41fd2a72d08e` |
| `source/emotion-ferplus-8.onnx` | downloaded, not deployable on current ATC | `a2a2ba6a335a3b29c21acb6272f962bd3d47f84952aaffa03b60986e04efa61c` |

OpenCV Zoo MobileFaceNet uses seven labels in this order:

`angry, disgust, fearful, happy, neutral, sad, surprised`.

The integration uses YuNet's five landmarks and a similarity transform to the
OpenCV canonical points before classification. The first implementation
classifies only the largest valid face; it does not claim multi-face expression
classification yet.

## Host baseline

From this directory, after installing `opencv-python` and `onnxruntime`:

```bash
python host_baseline.py /path/to/test.jpg
```

The tested local baseline on `openhisilicon-HIVIEW/res/p3.jpg` produced one face
and a `neutral` prediction with confidence `0.9051`. This is a computer-side
baseline, not board performance evidence.

## Board mode

The new executable is an opt-in mode so the existing YOLO program remains a
fallback:

```bash
FACE_EXPRESSION_MODE=1 \
FACE_MODEL_PATH=/opt/sample/yolov8/face_expression/face_detection_yunet-aipp.om \
EXPRESSION_MODEL_PATH=/opt/sample/yolov8/face_expression/facial_expression_mobilefacenet-aipp.om \
LD_LIBRARY_PATH=/opt/lib/npu:/opt/lib:/usr/lib \
./sample_yolov8_face
```

The display and RTSP paths continue to use VPSS channel 0, while the inference
thread consumes VPSS channel 1. The current first release intentionally
classifies only the largest face and overlays its label; no identity recognition
or psychological-state inference is performed.

The board path stabilizes the displayed expression label: seven-class
probabilities use EMA (`alpha=0.25`), a new label must be seen for four
consecutive classified frames, and the displayed label is held for at least
1000 ms unless the new probability is substantially higher. A face result may
survive a detection gap for 500 ms, after which it is cleared. If the smoothed
confidence is below `0.32`, the overlay shows `uncertain` instead of rapidly
switching between weak classes.

The current tuned detector threshold is `0.45`, and faces smaller than 80
pixels on either side are rejected before expression classification. These
settings reduce false face crops, which are a major source of unstable
expression predictions in the board scene.

## Trained research candidate

`training/checkpoints/ferplus_mobilenet_full.onnx` is a separately trained
MobileNetV2 classifier using the seven basic FER+ classes mapped to the runtime
order. It is not a fine-tuned copy of the OpenCV Zoo MobileFaceNet: the Zoo
model is retained as the baseline, while this candidate was selected because
its train/export path is available locally. The candidate achieved `0.7991`
validation accuracy and `0.7855` test accuracy on the downloaded FER2013/FER+
split. These are dataset metrics, not camera-scene accuracy.

The candidate was exported with input `[1,3,112,112]`, checked against
PyTorch (`max_abs_diff=3.8e-6` on a fixed random input), and converted with
`soc_version=OPTG` and static Y-only AIPP to
`converted/ferplus_mobilenet-aipp.om`. The source image mirror is retained as
a research artifact; its licensing and provenance must be reviewed before
product redistribution.

## ATC environment used

The local compiler is CANN `5.20.T6.2.B060`. The board-compatible target used by
the existing project is `soc_version=OPTG`. ATC also needs the CCE compiler path
and a Python helper environment on this host:

```bash
export PATH=/home/zhaojinxin/miniconda3/envs/atc/bin:$ASCEND/x86_64-linux/compiler/ccec_compiler/bin:$ASCEND/x86_64-linux/x86_64-linux/ccec_compiler/bin:$ASCEND/x86_64-linux/bin:$ASCEND/compiler/bin:$ASCEND/opp/bin:$PATH
export PYTHONPATH=/home/zhaojinxin/miniconda3/envs/atc/lib/python3.9/site-packages:$ASCEND/python/site-packages:$ASCEND/compiler/python:$ASCEND/compiler/python/site-packages
```

Do not use the latest opset-19 face ONNX directly with this ATC; it fails during
model parsing. Do not treat ATC success as board execution success: the `.om`
files still need to be loaded and executed on the SS928V100 board.
