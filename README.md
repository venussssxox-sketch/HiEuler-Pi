# HiEuler Pi · SS928V100 边缘视觉学习项目

这是一个从“能在开发板上跑通单张图片推理”，逐步推进到“摄像头实时取帧、NPU 推理、HDMI/RTSP 输出、人脸检测与七类表情识别”的学习型工程。

项目的重点不只是最终结果，也包括真实的问题定位过程：传感器型号判断错误、VI/VPSS 取帧超时、VENC/RTSP 封装、ATC 与板端运行时兼容、AIPP 输入格式，以及训练集偏差带来的泛化问题。失败的尝试、修正依据和评估边界都保留在[完整实验日志](日志.md)中。

## 当前成果

- 在 HiEuler Pi（SS928V100）上跑通 OS04A10 摄像头、VI/VPSS、NPU、HDMI 与 RTSP 链路。
- 完成 YOLOv8 的 `PT → ONNX → OM` 转换与板端推理验证。
- 集成 YuNet 人脸检测与 MobileFaceNet/自训练分类模型，支持实时人脸框和表情标签叠加。
- 完成七类个人摄像头数据采集工具及 FER+/摄像头混合微调流程。
- 记录模型局限：个人数据高分不代表跨人员泛化，数据许可与隐私需要单独审核。

## 成长路线

| 阶段 | 从问题到能力 | 验证结果 |
|---|---|---|
| 1. 环境与模型 | 学习 SDK、CANN、ATC 和模型格式 | 单图 NPU 推理约 25 ms |
| 2. 摄像头链路 | 从错误的 IMX347/OS08A20 配置定位到 OS04A10 | 2688×1520 实时取帧成功 |
| 3. 实时输出 | 分离高清显示与 640×640 推理，修复 VENC/RTSP | H.264 持续输出，RTSP 客户端可解码 |
| 4. 人脸与表情 | 排查裸 FP32 OM 执行卡住，定位静态 AIPP 要求 | YuNet + 表情模型板端连续执行 |
| 5. 数据与训练 | 从公开基线到个人采集、混合微调和外部留出评估 | FER+ 基线测试 78.55%；混合微调个人留出 95.71% |
| 6. 工程反思 | 修正“验证集高分即通用”的错误认识 | 明确按人员隔离与跨来源测试需求 |

更完整的阶段复盘见[项目进展](docs/PROGRESS.md)，模型与大文件说明见[产物清单](docs/ARTIFACTS.md)。

## 仓库结构

```text
.
├── docs/                     # 进展、复现和产物说明
├── models/face_expression/   # AIPP 配置、转换工具和主机基线
├── training/                 # 采集、训练、微调与实时测试脚本
├── results/                  # 可公开的实验参数、曲线和混淆矩阵
├── third_party/              # 上游项目版本说明
└── 日志.md                    # 从排错到验证的完整原始日志
```

第三方参考仓库以 Git 子模块固定版本。克隆时使用：

```bash
git clone --recurse-submodules https://github.com/venussssxox-sketch/HiEuler-Pi.git
cd HiEuler-Pi
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./scripts/check_repository.sh
```

## 快速使用

电脑端单图基线：

```bash
python models/face_expression/host_baseline.py /path/to/test.jpg \
  --face-model /path/to/face_detection_yunet_2023mar.onnx \
  --expression-model /path/to/facial_expression_mobilefacenet-clean.onnx
```

从 RTSP 流人工采集一个明确标签：

```bash
python training/capture_one_person_expression.py \
  --label happy --person person01 --target 300
```

训练 FER+ MobileNetV2 基线：

```bash
python training/train_ferplus_mobilenet.py \
  --fer /path/to/fer2013.csv \
  --ferplus training/FERPlus/fer2013new.csv \
  --out training/checkpoints/ferplus_mobilenet_full \
  --epochs 5
```

板端部署涉及厂商 SDK、交叉编译工具链和 CANN/ATC 环境，详见[复现指南](docs/REPRODUCING.md)。

## 数据、隐私与许可

仓库不包含个人面部照片、原始训练数据、模型权重或厂商 SDK。使用 FER2013 镜像、FER+、AffectNet、RAF-DB 等数据前必须自行核验授权范围。表情分类只描述画面中的外观类别，不应被解释为心理状态、身份或健康判断。

本仓库暂未声明统一开源许可证；第三方代码和模型分别遵循其上游许可。
