# 复现指南

## 1. 主机环境

建议使用 Python 3.10 或兼容版本创建独立虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

仓库中的 Python 文件可先做无硬件语法检查：

```bash
python -m py_compile \
  training/*.py \
  models/face_expression/*.py
```

## 2. 数据准备

- FER+ 标签来自仓库固定的 Microsoft FERPlus 子模块。
- FER2013 图片/CSV、个人采集照片和外部评估集不随仓库发布。
- 个人采集目录默认是 `training/datasets/camera_expr/person01/<label>/`。
- 数据使用前需核验来源、授权、知情同意和保存期限。

采集时由参与者主动选择并保持 `--label` 指定的表情。脚本只做人脸检测与裁剪，不使用模型预测作为训练真值。

## 3. 模型训练与导出

FER+ 基线和摄像头混合微调分别由以下脚本完成：

```text
training/train_ferplus_mobilenet.py
training/train_ferplus_camera_finetune.py
```

训练产物默认写入被 Git 忽略的 `training/checkpoints/` 或 `training/runs/`。发布指标时只复制必要的参数、CSV 和图表到 `results/`。

## 4. ATC 转换

本项目实测环境为 CANN `5.20.T6.2.B060`，目标参数为 `soc_version=OPTG`。路径因本机安装位置而异，请先编辑或通过环境变量替代 `models/face_expression/convert_models.sh` 中的本地路径。

板端 MPP 输入路径使用 NV12；实测中裸 NCHW FP32 模型能加载但执行不返回，而加入静态 YUV420SP AIPP 的同结构模型可以执行。因此必须分别验证：

1. ATC 转换成功；
2. 板端模型加载成功；
3. 匹配大小的输入数据集创建成功；
4. `aclmdlExecute()` 实际返回；
5. 输出数值与主机基线在允许误差内一致。

## 5. 板端运行

典型环境变量和可选模式：

```bash
export LD_LIBRARY_PATH=/opt/lib/npu:/opt/lib:/usr/lib:$LD_LIBRARY_PATH
export FACE_EXPRESSION_MODE=1
export FACE_MODEL_PATH=/opt/sample/yolov8/face_expression/face_detection_yunet-aipp.om
export EXPRESSION_MODEL_PATH=/opt/sample/yolov8/face_expression/ferplus_mobilenet-aipp.om
./sample_yolov8_face
```

启动前确认没有旧进程占用 VI/ISP/VPSS/VENC。调试阶段异常退出可能留下媒体资源状态，重复启动前应检查进程和清理情况。

## 6. 验收边界

- 数据集准确率不等于摄像头场景准确率。
- 同一人的连续帧随机拆分会显著高估泛化能力。
- ATC 成功不等于板端执行成功。
- 模型输出的表情类别不是心理状态判断。
- 日志中的 IP、路径和 PID 只是当时环境记录，复现时应替换为自己的配置。

