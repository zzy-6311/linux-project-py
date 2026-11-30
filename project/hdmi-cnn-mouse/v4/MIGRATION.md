# v4 新镜像迁移

## 从旧板留档的运行文件

| 文件 | 用途 |
| --- | --- |
| `weights/320x192/model-int8.rknn` | YOLO26n 320×192 INT8，单实例绑定 NPU 核 0 |
| `app/*.py`、`app/edid/1080p120.bin` | HDMI 采集、最近邻缩放、推理、DRM 显示和控制。入口为 `app/launch.py` |
| `driver/` | 鼠标桥接模块源码、UAPI 头、Makefile 和旧系统上的已验证二进制 |
| `portable.sha256` | 待迁移文件清单，在 v4 根目录运行 `sha256sum -c portable.sha256` |

迁移时保留表里的相对路径。训练权重、ONNX、其他分辨率模型和测速数据留在工程归档即可。当前路径使用 GStreamer 最近邻缩放，无需部署实验性的 RGA 桥接库。

## 旧板参考环境

旧板为 AArch64、Linux 6.12.69、Python 3.14.5、OpenCV 4.13.0、NumPy 2.4.0、GStreamer 1.28.2。运行程序通过 `/usr/lib/librknnrt.so` 使用 RKNN Runtime 2.5.0。以上版本供对照，新镜像按实际 ABI 和功能验证。

烧录新系统后检查：

1. 读取 `/etc/os-release`、`/proc/version`、`/lib/modules/$(uname -r)`，核对内核配置、构建产物与 SDK。旧 `.ko` 仅用于 ABI 匹配的内核。即使版本号相同，也要核对配置、符号版本和模块签名；不匹配就用新镜像对应的内核构建树重编译。
2. 检查 Python 能导入 `cv2`、`numpy`，RKNN Runtime 库和内核 NPU 驱动能推理该模型。GStreamer 需提供 `v4l2src`、`kmssink`、`videoscale` 和 `appsink`；用 `gst-inspect-1.0` 逐项检查。
3. 用 `v4l2-ctl --list-devices` 和 `modetest -M rockchip` 核对 HDMI RX 节点、DRM connector/plane ID 和 1920×1080@120 模式。当前程序依赖板上 DRM 资源编号，应按新镜像枚举结果确认。显示器报告模式优先，必要时才使用自定义模式。检查启动 Logo 或桌面服务是否占用显示资源。
4. 读取 `/sys/class/udc` 和现有 USB gadget 配置，确认 OTG 控制器和占用者。旧系统桥接模块用 `udc_name=fc000000.usb`。新系统要先确认控制器和官方 ADB gadget 的绑定情况，再加载模块。必须保留串口或 SSH 用于恢复。

## 新板验收顺序

1. 只启动视频和模型，确认 HDMI 进出画面、显示比例、120 Hz 模式和推理帧率。
2. 加载匹配内核的鼠标桥接模块，确认 `/dev/zzy_mouse_bridge`、接收器、OTG 枚举和物理鼠标透传。再使用 `--mouse-control` 验证侧键开关和控制；默认 AUTO OFF。
3. 全链路通过后，再根据新镜像的 init 机制配置开机服务。最后注入根文件系统并重打包，重新烧录做断电冷启动验收。

## Debian 13 新镜像实查

SSH 使用 `zzy` 登录成功。v4 的 15 个运行文件已上传到 `~/hdmi-v4-test`，板端 SHA-256 全部通过。系统为 AArch64、Linux 6.12.69。已看到 HDMI RX `/dev/video80`、两个 HDMI DRM connector、两个 UDC，以及绑定到 RKNPU 的 `fdab0000.npu`。节点和驱动存在，实际视频、推理与鼠标链路待验证。

镜像缺少 Python、OpenCV、NumPy、GStreamer 工具与 RKNN Runtime。候选依赖为 Debian 的 `python3`、`python3-opencv`、`python3-numpy`、`gstreamer1.0-tools`、`gstreamer1.0-plugins-base`、`gstreamer1.0-plugins-good`、`gstreamer1.0-plugins-bad`、`v4l-utils` 和 `libdrm-tests`。本机已有 Toolkit2 2.5.0 的 Linux AArch64 `librknnrt.so`。

APT 试算需要下载约 301 MB，安装额外占用 1,314 MB。原 SDK 记录将 rootfs 镜像制作为 1 GiB，板上 `/dev/mmcblk0p8` 虽有 53.3 GiB，ext4 文件系统仍约 974 MiB。需要先扩展测试板的根文件系统，SDK 侧也要为依赖和后续运行预留空间。扩容和安装尚未执行。

### Debian 实机部署结果（2026-11-30）

对现有 p8 在线执行 resize2fs，将 ext4 扩至 4 GiB。先 apt-get update，再安装上文的 Debian 包。安装 Linux AArch64 RKNN Runtime 2.5.0 到 /usr/lib/librknnrt.so。Debian kmssink 缺少厂商 fullscreen、sync-mode 和 force-aspect-ratio 属性，应用已适配并更新迁移清单。

实测 HDMI IN 3840×2160p60，HDMI OUT 1920×1080p120。5 秒测试稳定段检测约 59.91 FPS，NPU 调用约 3.4 ms。向 RX 写入 app/edid/1080p120.bin 后本次输入仍为 4K60。驱动已识别物理接收器，OTG 尚未枚举。后台已启动持续检测，日志 /tmp/v4-debian-live.log。待验证鼠标链路、新镜像的 1080p120 输入和冷启动。

### 重启后 HDMI RX 验证

Debian 冷启动后 /dev/video80 恢复默认 EDID，SHA-256 为 483755715c488acb3fb8f8988a9a41a235f41f2df88bbf4a826b5db5a6a9830c。此表未公布 VIC 63，Windows 枚举 RKP3588，板端锁定 1920×1080p60。运行时写入测试表并回读一致，但 Windows 仍能读到旧表。下一项实验通过 V4L2 power_present 确认源端断开，再写入带独立产品 ID 的测试表，在重新插线后比对 Windows 读取的 EDID 与板端时序。冷启动的 120 Hz 握手尚待验收。

断开 HDMI IN 后，V4L2 确认 power_present=0，再写入并回读测试 EDID。接回后 Windows 枚举新产品 ID RKP3589，板端锁定 1920×1080p120.00，像素时钟 297.008 MHz。DRM 输出同为 1080p120。实时视频和检测约 105 FPS，NPU 调用约 3.3–3.5 ms。通过验证的 EDID 保存于 app/edid/1080p120-rkp3589.bin。该表使用独立产品 ID，并把 1080p120 设为首选详细时序。本次验证为断线加载后重新插入，线一直插着的冷启动尚待验证。

### Debian 1080p120 叠加层复测

原始 V4L2 和 GStreamer DMA-BUF 采集均为 120 FPS。显示与推理同时运行时，暂停 HUD 提交约 120 FPS，固定 5 Hz 提交约 115 FPS，固定 15 Hz 提交约 105 FPS。软件转色和 cairooverlay 的单显示层试验低于 10 FPS。

应用改为在框的显示内容、控制状态或每秒统计变化时才提交 HUD。无目标画面的稳定段实测约 119 FPS，NPU 调用约 3.3 ms。框的绘制仍按最多 15 Hz 检查更新。持续运动目标和逐帧叠加需另行验证。

画框压力测试使用随推理计数移动的合成框，实际 NPU 推理持续运行。HUD 上限 15 Hz 时实测提交约 15 次/秒、视频和推理约 105 FPS。上限 120 Hz 时实测提交约 61 次/秒、视频和推理约 60–61 FPS。正式运行恢复默认 15 Hz 上限与按内容更新。屏幕和日志分别显示推理完成帧率、累计完成数和 HUD 提交帧率。无目标时，约 6 秒内推理完成计数从 1541 增至 2256，HUD 提交数从 13 增至 19。

### Debian 鼠标桥接与画框性能难点

linux-shubiao 项目中的 zzy_mouse.ko 是早期字符设备驱动。v4 使用归档的 driver/zzy_mouse_bridge.ko，Python 控制程序通过 /dev/zzy_mouse_bridge 调用它。Debian 6.12.69 实测可加载该模块。模块安装到 /lib/modules/6.12.69/extra，执行 depmod，并通过 modprobe.d 指定 fc000000.usb、通过 modules-load.d 配置开机加载。开机加载配置尚未复测。

内核模块加载、USB 枚举和透传启用是三个步骤。USB 已 configured 且接收器存在时，若跳过 driver_control.py start，应用的 AI 会话仍会返回 ENODEV。先启用透传再启动带 --mouse-control 的应用，已实测通过，自动控制初始化为 OFF。驱动统计显示 USB 报告已完成且无错误。实体侧键与命中效果待现场验证。

画框压力测试中，输入与输出均锁定 120 Hz，实际送显与完成推理则随 HUD 提交频率下降。每秒 15 次 HUD 提交时约 105 FPS，提高上限后实际约 61 次提交，同期视频与推理约 60 FPS。现有对照只定位到叠加提交路径，尚未确认是 DRM 提交等待还是采集缓冲回收延迟。正式版保留按内容更新的 HUD，屏幕仅显示 VIDEO、NPU 和 HUD 的速率。无目标时实测约 119 FPS。逐帧画框与实际 120 FPS 同时成立仍待验证。

## 写入 SDK 镜像的配置清单

以下以已经启动并验证的 Debian 13、AArch64、Linux 6.12.69 为基础。离线镜像内的路径以目标根文件系统为根。应用建议安装到 /opt/hdmi-v4，测试板目前使用 /home/zzy/hdmi-v4-test。

| 项目 | 测试板结果 | SDK 落地 |
| --- | --- | --- |
| 根文件系统 | 4 GiB ext4，当前使用约 2.2 GiB。板上通过 resize2fs 扩容 | 制作至少 4 GiB 的 rootfs.img，并核对 SDK 分区表为 rootfs 留足空间 |
| Debian 运行包 | Python 3.13、OpenCV 4.10、NumPy 2.2、GStreamer 1.26 | 在目标 rootfs 中安装 python3、python3-opencv、python3-numpy、gstreamer1.0-tools、gstreamer1.0-plugins-base、gstreamer1.0-plugins-good、gstreamer1.0-plugins-bad、v4l-utils、libdrm-tests |
| RKNN Runtime | 2.5.0 Linux AArch64，实际运行了 INT8 模型 | 安装匹配的 librknnrt.so 到 /usr/lib/librknnrt.so，使用目标系统的 ldconfig 更新缓存 |
| 应用和模型 | 已在 Debian 上跑通 HDMI、NPU、控制会话 | 按 portable.sha256 复制并校验文件。把已验证的 app/edid/1080p120-rkp3589.bin 也纳入镜像打包清单 |
| 鼠标驱动 | 6.12.69 下模块已加载，无线接收器已识别，fc000000.usb 已 configured，透传和 AI 会话已启动 | 安装 zzy_mouse_bridge.ko 到 /lib/modules/6.12.69/extra 并生成模块依赖。复制下文两个模组配置文件。内核构建变化时重新验证模块兼容性 |
| HDMI IN | 源端断开时写入 RKP3589 EDID，重新连接后实测 1080p120 | 设计早期 EDID 初始化步骤，通过 sysfs 定位 stream_hdmirx，写入并回读校验。必须再验证线一直插着的冷启动协商 |
| HDMI OUT | DRM 下实测 1080p120 | 使用 app/launch.py。当前无输出 EDID 时可用 --allow-custom-1080p120 回退。启动前核对输出端已连接和实际 DRM 模式 |
| 联网和 SSH | NetworkManager 与 ssh 均已启用 | 保留这两个服务。需要开机联网的部署环境应单独提供网络配置和 SSH 公钥 |

### 开机运行顺序

1. 加载鼠标模块，初始化 HDMI RX EDID，等电脑视频信号锁定和 HDMI OUT 就绪。
2. 等无线接收器识别且 USB OTG 已 configured，再运行 python3 app/driver_control.py start 启用透传。
3. 由 systemd 启动 app/launch.py，工作目录为 /opt/hdmi-v4。沿用 --allow-custom-1080p120 --scale-method nearest-neighbour --no-videorate --mouse-control。鼠标自动控制启动状态为 OFF。测试板采用 OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=1 和 CPU 4–7 亲和性。USB 未就绪时，预览可先运行，控制服务等设备就绪后启动完整控制会话。
4. 烧录后做断电冷启动，检查连接器与输入时序、驱动状态、透传开启、实时检测重启后的日志。开机加载驱动和自动启动应用尚未通过冷启动整体验收。

模块配置内容如下。

- /etc/modules-load.d/zzy_mouse_bridge.conf 写入 zzy_mouse_bridge
- /etc/modprobe.d/zzy_mouse_bridge.conf 写入 options zzy_mouse_bridge udc_name=fc000000.usb

### 串口默认登录 zzy

测试板实际串口为 ttyFIQ0，服务为 serial-getty@ttyFIQ0.service。目标根文件系统中确保 zzy 用户存在，然后添加 /etc/systemd/system/serial-getty@ttyFIQ0.service.d/autologin.conf。

```ini
[Service]
ExecStart=
ExecStart=-/sbin/agetty --autologin zzy --noreset --noclear --keep-baud 115200,57600,38400,9600 - ${TERM}
```

这个 drop-in 仅让板子的物理调试串口直接进入 zzy。应用由 systemd 启动，串口登录与应用启动互相独立。SSH 可用公钥免输密码，zzy 的 sudo 仍按镜像内既有策略认证。此处记录 SDK 配置，测试板当前未启用自动登录。
