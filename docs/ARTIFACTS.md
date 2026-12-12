# 模型与数据产物

为控制仓库体积并保护隐私，模型权重、原始图片、数据集、OM/ONNX/PT 文件不提交到 Git。下表用于定位和校验关键产物。

| 产物 | 用途 | SHA256 / 指标 |
|---|---|---|
| `yolov8n.om` | 板端目标检测基线 | `aa65893c8a3b3b471cecc73ff167fe46ea81265e0fca1c6c55cdacfa473a2124` |
| `face_detection_yunet-aipp.om` | 640×640 NV12 人脸检测 | `f924fd78229fffac64171b1b2be7f5ec1a5e0c717cc389c8b1ba5e18889b14b7` |
| `facial_expression_mobilefacenet-aipp.om` | 112×112 NV12 七类表情基线 | `bb968a9dcacac5cbba10d2f07a25e79a93ffb8932e00ba79138a41fd2a72d08e` |
| `ferplus_mobilenet-aipp.om` | 自训练 FER+ MobileNetV2 | `95fcec0ad22ef061c5aaffcdacac54da2d8219e20d1701576e27b6bf27ad2962` |
| `ferplus_mobilenet_full.pt` | FER+ 基线 checkpoint | 验证 79.91%，测试 78.55% |
| `ferplus_mobilenet_camera_v1.pt` | FER+ + 个人照片混合微调 | 个人留出 95.71% |
| `yolov8n-expr-v1-112-aipp.om` | 112×112 YOLOv8 分类板端模型 | 详见模型目录 README 与原始日志 |

完整的来源、输入输出、AIPP 约定和更多校验值见 `models/face_expression/README.md`。

## 本地目录约定

```text
models/face_expression/source/       # 下载或导出的 ONNX/PT
models/face_expression/converted/    # ATC 生成的 OM
training/checkpoints/                # PyTorch/ONNX 训练产物
training/datasets/                   # 原始或个人数据
training/external_eval/              # 外部评估集
training/runs/                       # 训练运行目录
```

上述目录中的二进制或隐私数据均由 `.gitignore` 排除。若未来发布权重，建议使用带来源、许可、模型卡和校验值的 GitHub Release，而不是直接提交到 Git 历史。

