# v4 · 1080p120 实时检测与 USB 鼠标控制

发布模型位于 `weights/320x192/model-int8.rknn`，采用 YOLO26n INT8、NPU 单核单实例。同目录的 `best.pt` 是同一入选模型的训练权重。程序位于 `app/`，入口为 `app/launch.py`，鼠标桥接模块及源码位于 `driver/`。选型实验源码保存在 `src/`。

## 选型结果

四组实验的最佳 PT 和上板实测 INT8 RKNN 均按尺寸保存。各目录内的文件名分别是 `best.pt` 和 `model-int8.rknn`。

| 测试分支 | 权重目录 |
| --- | --- |
| 320×192，入选 | `weights/320x192/` |
| 320×320 | `weights/320x320/` |
| 640×384 | `weights/640x384/` |
| 640×640 | `weights/640x640/` |

| 30 秒、120 Hz 板端回放 | 推理吞吐 | 端到结果延迟 P50 / P95 |
| --- | ---: | ---: |
| 320×192 单实例 | 119.90 FPS | 5.16 / 5.44 ms |
| 320×320 单实例 | 119.87 FPS | 7.39 / 7.65 ms |
| 640×384 两实例 | 119.87 FPS | 11.93 / 12.15 ms |
| 640×640 三实例 | 119.83 FPS | 21.35 / 21.60 ms |

320×192 单实例满足这组回放的吞吐目标，且延迟最低。1080p120 实机测试采用最近邻缩放、跳过 videorate 并绑定 CPU 4–7。采集到结果的 P50/P95 为 4.50/5.74 ms，计时不包含显示器扫描和鼠标动作。

## 运行与迁移

在匹配的 RK3588 系统上安装 RKNN Runtime、Python、GStreamer 和 DRM/V4L2 依赖。需要鼠标控制时，先加载驱动并等待 OTG 枚举，再运行 `python3 app/driver_control.py start`。运行入口可使用以下参数。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 4-7 python3 -B -u app/launch.py \
  --allow-custom-1080p120 --scale-method nearest-neighbour --no-videorate --mouse-control
```

自动控制默认关闭，由鼠标侧键切换。实机迁移和排障记录见 [MIGRATION.md](MIGRATION.md)。独立部署材料和 SDK 打包记录见 [v5](../v5/README.md)。开发工程位于 `G:/python-project/linux-project/project/linux-hdmi-preview`。
