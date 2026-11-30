# RK3588 HDMI 实时目标检测与 USB 鼠标桥接

这是一个运行在 RK3588 开发板上的端侧视觉项目。开发板通过 HDMI 接收电脑画面，使用 NPU 检测训练场景中的小球，再通过 HDMI 输出带检测框和帧率的画面。板上的 USB 鼠标桥可以转发实体鼠标输入，也可以在侧键开启后，根据检测结果向电脑发送移动和点击。

项目涵盖从 **YOLO26n 模型选型、RKNN INT8 部署和实时视频处理**，到 **Linux 鼠标驱动、Debian 13 根文件系统和 Rockchip 固件打包** 的完整实现。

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
| [v1](v1/README.md) | 第一版 HDMI 检测、画框和 USB 鼠标控制 |
| [v2](v2/README.md) | 四种 YOLO26n 输入尺寸对比与 320×192 RKNN 转换 |
| [v3](v3/README.md) | NPU 多核调度、内存优化和三个实测 RKNN 分支 |
| [v4](v4/README.md) | 四种尺寸的板端 120 Hz 回放、低延迟选型和实时应用 |
| [v5](v5/README.md) | Debian 13 移植、完整部署文件和 SDK 镜像构建 |
