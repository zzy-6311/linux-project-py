# RK3588 HDMI 实时目标检测与 USB 鼠标桥接

这是一个运行在 RK3588 开发板上的端侧视觉项目。开发板通过 HDMI 接收电脑画面，使用 NPU 检测训练场景中的小球，再通过 HDMI 输出带检测框和帧率的画面。板上的 USB 鼠标桥可以转发实体鼠标输入，也可以在侧键开启后，根据检测结果向电脑发送移动和点击。

项目涵盖从 **YOLO26n 模型选型、RKNN INT8 部署和实时视频处理**，到 **Linux 鼠标驱动、Debian 13 根文件系统和 Rockchip 固件打包** 的完整实现。

项目的主要工程目标是让 HDMI 画面在板上完成低延迟检测和显示，并把检测结果用于可手动启停的鼠标控制。最终交付为可烧录固件，v5 HPD 修复版已由项目作者完成上板整体验收。

## 系统架构

```mermaid
flowchart LR
    PC["电脑 HDMI 输出"] --> RX["RK3588 HDMI IN"]
    RX --> Video["原画"]
    RX --> Scale["缩放与预处理"]
    Scale --> NPU["YOLO26n INT8 · RK3588 NPU"]
    NPU --> HUD["检测框与帧率"]
    Video --> OUT["DRM/KMS · HDMI OUT"]
    HUD --> OUT
    OUT --> Display["外接显示器"]
    Mouse["实体鼠标接收器"] --> Bridge["Linux 内核鼠标桥"]
    NPU --> Control["侧键启用的控制会话"]
    Control --> Bridge
    Bridge --> HID["USB OTG · HID 鼠标"]
    HID --> Host["电脑 USB 输入"]
```

视频显示、推理和画框分别计数。鼠标控制直接读取最新的可用推理结果，画框按独立频率更新。自动控制启动时关闭，实体鼠标可正常透传。

## 实测表现

测试平台为正点原子 ATK-DLRK3588，运行 Debian 13 ARM64、Linux 6.12.69 和 RKNN Runtime 2.5.0。部署模型为 **YOLO26n 320×192 INT8，NPU 单核单实例**。

| 项目 | 测试结果 |
| --- | --- |
| HDMI 输入与输出 | 均锁定 1920×1080 @ 120 Hz。输入端在断线加载 EDID 后重新接线验证 |
| 120 Hz 板端回放 | 推理吞吐 119.90 FPS，端到结果的 P50 / P95 为 5.16 / 5.44 ms |
| HDMI 实采延迟 | 采集到检测结果的 P50 / P95 为 4.50 / 5.74 ms。显示扫描和鼠标动作耗时另计 |
| Debian 实时运行 | 无目标且叠加层按内容更新时，视频和推理均约 119 FPS |
| 持续更新检测框 | 约 15 次 HUD 提交/秒时，视频和推理均约 105 FPS。更频繁的提交会进一步降低吞吐 |

1080p120 是 HDMI 链路的时序，表中的视频 FPS 和推理 FPS 是应用实际处理的帧数。逐帧画框并维持 120 FPS 仍待验证。测试口径与版本差异见 [v4 性能记录](v4/README.md) 和 [v5 移植记录](v5/MIGRATION.md)。

## 工程实现

| 环节 | 实现方式与关键取舍 | 源码或记录 |
| --- | --- | --- |
| 模型训练与选型 | 以 1920×1080 的小球画面为数据源，按来源视频切分训练和验证数据。比较多种输入尺寸，先用 PC 评估精度和耗时，再用 RK3588 上的回放与实采验证实时配置。 | [v2 选型记录](v2/README.md)、[v4 实时选型](v4/README.md) |
| 模型转换与部署 | 从最佳 PyTorch 检查点导出 ONNX，再用 RKNN Toolkit2 转换。v2 留存 FP16 / INT8 对照，最终部署使用 Runtime 2.5.0 的 320×192 INT8 模型。程序以 Python `ctypes` 调用 `librknnrt.so`，复用预处理和输出缓冲。 | [RKNN 运行时封装](v5/app/rknn_runtime.py)、[I/O 实现](v5/app/io_variants.py) |
| HDMI 采集与分流 | 通过 sysfs 寻找 `stream_hdmirx`，用 V4L2 查询真实时序。GStreamer 的 `v4l2src` 使用 DMA-BUF，原画直送显示分支，推理分支缩小后通过 `appsink` 取帧。队列只保留最新画面，避免处理速度波动时积压旧帧。 | [GStreamer 封装](v5/app/gst_support.py)、[主程序](v5/app/main.py) |
| 推理与坐标还原 | 正式路径采用最近邻缩放，16:9 画面缩到 320×180，再转换 RGB 并补边到 320×192。根据输出张量解码、过滤低置信度目标，再按缩放和补边参数将框映射回显示坐标。测试过 RGA 双线性缩放与 RKNN DMA 输入两条可选路径，最终根据实测选用当前配置。 | [NPU 模型入口](v5/app/npu_model.py)、[目标框处理](v5/app/yolo_helpers.py) |
| HDMI 输出与 HUD | 通过 DRM/KMS 选择输出模式，视频和透明 BGRA 叠加层分别占用显示平面。叠加层只在框、控制状态或统计变化时提交，减少叠加更新对视频和推理吞吐的影响。适配了 Debian 的 `kmssink` 属性差异。 | [显示启动入口](v5/app/launch.py)、[主程序](v5/app/main.py)、[迁移记录](v5/MIGRATION.md) |
| USB 鼠标桥 | C 内核模块连接 Linux 输入子系统和 USB Gadget，将实体鼠标事件封装为 HID 报告。Python 应用通过 `/dev/zzy_mouse_bridge` 的 ioctl 管理控制会话并提交相对移动、按钮报告。内核透传可以独立工作。 | [桥接驱动](v5/driver/zzy_mouse_bridge.c)、[用户态接口](v5/driver/zzy_bridge_uapi.h)、[透传工具](v5/app/driver_control.py) |
| 推理结果到鼠标 | 控制线程取最新的有效检测结果，选择视口内靠近中心的目标。根据视场角和灵敏度把画面偏移转换为相对 HID 计数。通过会话 generation 和帧时间戳过滤切换前或动作前的结果，再执行移动、点击及等待。默认控制节奏的固定等待为移动后 15 ms、按住 10 ms、释放后 5 ms，USB 报告本身的耗时另计。 | [控制逻辑](v5/app/aim_control.py)、[帧时间戳与控制线程](v5/app/main.py) |
| 镜像与冷启动 | 沿用 SDK 的 Loader、U-Boot、内核及分区表。通过 WSL、QEMU 和 ARM64 chroot 将应用、依赖、模型、模块和 systemd 配置写入 Debian 13 ext4。用 `afptool` 与 `rkImageMaker` 打包，再解包比对分区并校验 SHA-256。 | [启动服务](v5/rootfs-overlay/etc/systemd/system/hdmi-v5.service)、[SDK 构建实录](v5/SDK构建实录.md) |

## 迭代中解决的问题

### 多核吞吐与实时延迟

v3 的 640×640 实验中，三个独立实例达到 126.67 FPS，平均每帧耗时 23.55 ms。单核单实例虽只有 47.77 FPS，但平均每帧为 20.84 ms。v4 转而比较相同 120 Hz 输入下的端到结果延迟。320×192 单实例达到 119.90 FPS，P95 为 5.44 ms，640×640 三实例在这轮回放中的 P95 为 21.60 ms。最终选了能跟上输入、同时等待较短的配置。 [v3 多核实验](v3/README.md) · [v4 回放对照](v4/README.md)

### HDMI 能锁定 120 Hz，应用却只有约 105 FPS

拆开测试后，V4L2 与 GStreamer 原始采集均达到约 120 FPS。暂停 HUD 提交时，视频和推理接近 120 FPS。每秒提交约 5 次或 15 次 HUD 时，两者分别约为 115 FPS 和 105 FPS。正式版改成按内容更新 HUD，并单独记录视频、推理和 HUD 提交速率。无目标场景约 119 FPS，持续画框仍有效能开销。对照实验定位到了叠加提交路径，具体的 DRM 等待或缓冲回收瓶颈尚未确认。 [HUD 排查记录](v5/MIGRATION.md)

### 固件冷启动后 Windows 只提供 60 Hz

首版 v5 中，板子在开机后约 5.13 秒已接收 1080p60，EDID 服务约 6.17 秒才写入支持 120 Hz 的新表。V4L2 回读正确，但 Windows 仍识别旧产品 ID。先在测试板验证 HPD 处理顺序，再移植进固件。拉低 HPD，等 6 秒后写入并校验 EDID，再等 6 秒恢复 HPD。保持 HDMI 连线做断电测试后，Windows 枚举为 RKP3589，板端锁定到 1080p120。修复版完成重新打包、解包比对和烧录整体验收。 [EDID 初始化脚本](v5/rootfs-overlay/usr/local/libexec/hdmi-v5-edid) · [冷启动构建实录](v5/SDK构建实录.md)

### USB 已枚举但控制会话打不开

调试时出现 USB 已处于 `configured`、接收器已识别，但开启 AI 会话仍返回 `ENODEV`。检查驱动状态后确认还需要显式开启鼠标透传。最终启动顺序是加载匹配 6.12.69 的驱动、等待 OTG 枚举、执行 `driver_control.py start`，再启动鼠标控制会话。设备未就绪时由 systemd 重试。 [启动脚本](v5/rootfs-overlay/usr/local/libexec/hdmi-v5-start) · [移植记录](v5/MIGRATION.md)

## 硬件接线

| 接线 | 用途 |
| --- | --- |
| 电脑 HDMI OUT → 板子 HDMI IN | 提供待检测画面 |
| 板子 HDMI OUT → 显示器 | 查看原画、检测框和帧率 |
| 鼠标接收器 → 板子 USB Host | 输入实体鼠标事件 |
| 板子 USB OTG → 电脑 USB | 枚举为 HID 鼠标并传回鼠标报告 |
| 板子调试串口 → 电脑 | 查看启动日志及登录系统 |

## 部署与当前状态

v5 使用原 SDK 的 Loader、U-Boot、内核和分区表，换入 3.5 GiB 的 Debian 13 根文件系统。镜像集成应用、模型、鼠标桥接模块、EDID 初始化、systemd 开机服务和串口自动登录 `zzy`。

**v5 HPD 修复版已完成烧录和板端整体验收。** 修复后，HDMI 线保持连接时经断电冷启动可协商到 1080p120。构建产物也已通过双层解包和分区比对。

- [v5 部署说明](v5/README.md) 提供程序入口、模型、驱动和根文件系统配置。
- [SDK 构建实录](v5/SDK构建实录.md) 提供构建命令、产物 SHA-256 和上板验收记录。最终烧录镜像名为 `atk_dlrk3588_debian13_hdmi_v5_hpd_update.img`，约 3.61 GiB。

## 版本索引

| 版本 | 内容 |
| --- | --- |
| [v1](v1/README.md) | 打通 HDMI 显示、RKNN 检测和侧键启停的 USB 鼠标控制 |
| [v2](v2/README.md) | 对比四种 YOLO26n 输入尺寸，选出 320×192 进入板端验证，保留各分支最佳权重及 FP16 / INT8 转换产物 |
| [v3](v3/README.md) | 对比单核、联合多核与多实例调度，并测试缓冲复用，保留三个板端实测模型分支 |
| [v4](v4/README.md) | 在 120 Hz 板端回放和 HDMI 实采中选定 320×192 单核单实例，优化预处理和控制时序 |
| [v5](v5/README.md) | 适配 Debian 13、固化驱动和服务、修复 120 Hz 冷启动协商并发布验收通过的镜像 |
