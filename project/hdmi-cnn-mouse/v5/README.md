# v5 · Debian 13 移植和 SDK 镜像

v5 保存最终板端代码、模型、驱动和镜像配置。后续 SDK 打包直接从本目录取文件。训练和实验数据由开发工程管理。

## 已完成的板端验证

- 在 Debian 13、AArch64、Linux 6.12.69 上把 ext4 扩到 4 GiB，安装 Python、OpenCV、NumPy、GStreamer、V4L2 和 DRM 工具以及 RKNN Runtime 2.5.0。
- 适配 Debian 版 `kmssink`，运行 320×192 INT8 模型。HDMI IN 断线时加载 RKP3589 EDID，再接回电脑，实测输入和输出均为 1080p120。
- 验证 `zzy_mouse_bridge.ko` 能加载、USB OTG 能枚举，并跑通先开启透传再启动应用的顺序。
- 用移动测试框复现 HUD 提交引起的掉帧。约 15 次 HUD 提交/秒时，视频与推理约 105 FPS。约 61 次提交/秒时，两者约 60 FPS。无目标且按内容更新 HUD 时约 119 FPS。具体阻塞点和逐帧画框下的 120 FPS 尚待验证。

详细过程和环境清单见 [移植记录](MIGRATION.md)。

## 配置文件

| 文件 | 用途与状态 |
| --- | --- |
| [modules-load 配置](rootfs-overlay/etc/modules-load.d/zzy_mouse_bridge.conf) | 开机加载桥接模块，已在测试板写入，待重启验收 |
| [modprobe 配置](rootfs-overlay/etc/modprobe.d/zzy_mouse_bridge.conf) | 指定 OTG 控制器 `fc000000.usb`，已验证模块使用此控制器 |
| [串口登录配置](rootfs-overlay/etc/systemd/system/serial-getty@ttyFIQ0.service.d/autologin.conf) | 调试串口自动登录 `zzy`，待写入 SDK 镜像及验收 |
| [1080p120 EDID](app/edid/1080p120-rkp3589.bin) | 已通过断线写入、重连验证，待验证 HDMI 一直插着时的冷启动 |

## 部署文件

- `app/` 保存完整的 HDMI、推理、HUD、鼠标控制代码及选定的 EDID。运行入口为 `app/launch.py`，另附可选 RGA 缩放源码。
- `weights/320x192/model-int8.rknn` 是板端实测使用的模型。把 `app/` 和 `weights/` 一起放到目标系统的 `/opt/hdmi-v4/`，保留相对路径。
- `driver/` 保存鼠标桥接驱动源码、UAPI 头文件、Makefile 和 Linux 6.12.69 模块。打包时按移植记录安装模块并生成依赖。
- `rootfs-overlay/` 对应目标镜像的根目录，含配置和 AArch64 `librknnrt.so` 2.5.0。Rockchip 许可随包留档于 `licenses/`。

在 v5 根目录运行 `sha256sum -c portable.sha256` 可校验全部 25 份部署文件，约 12.06 MiB。开机应用服务和 EDID 初始化脚本位于 `rootfs-overlay/`，Debian 软件包在镜像构建时安装。

## SDK 打包与验收记录

最终烧录文件为 `atk_dlrk3588_debian13_hdmi_v5_hpd_update.img`。修复版已通过解包比对和烧录后的板端整体验收。保持 HDMI 接线断电冷启动后，输入可协商到 1080p120。构建命令和校验值见 [SDK 构建实录](SDK构建实录.md)。

## 发布目录清理

清理前按文件实际字节统计，v4 约 232.32 MiB。补回各测试分支的最佳权重后，五版合计约 105 MiB。以下为 v4 清理前的主要占用。

| v4 目录 | 大小 | 内容 |
| --- | ---: | --- |
| `data/` | 76.40 MiB | 其中 120 帧视频缓存 `video3-120frames.npz` 占 76.39 MiB |
| `weights/` | 74.03 MiB | 四组模型各留有 PT、ONNX、RKNN。四个 ONNX 合计约 36.8 MiB |
| `work/` | 60.36 MiB | 训练、转换中间产物，包含工作目录里的 ONNX、参考数据和检查点。已由 Git 忽略 |
| `results/` | 21.12 MiB | 评估结果及参考数据，其中 640×384 的参考 NPZ 占 7.76 MiB |

各版本的选型结果保存在对应 README 中。训练素材、运行日志和中间产物由开发工程管理。
