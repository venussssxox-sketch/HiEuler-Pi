# 第三方依赖

本项目用 Git 子模块固定参考仓库版本，避免复制上游历史和大体积二进制。

| 路径 | 上游 | 用途 |
|---|---|---|
| `OpenIPC-sensors-os04a10-reference` | OpenIPC/sensors | OS04A10 寄存器与传感器配置参考 |
| `openhisilicon-HIVIEW` | openhisilicon/HIVIEW | HiSilicon 媒体/RTSP 工程参考 |
| `training/FERPlus` | microsoft/FERPlus | FER+ 标签与训练参考 |
| `training/opencv_zoo` | opencv/opencv_zoo | YuNet 与表情模型参考 |

初始化或更新：

```bash
git submodule update --init --recursive
```

每个子模块遵循其上游许可证；固定版本不表示本仓库拥有或重新许可其中内容。

