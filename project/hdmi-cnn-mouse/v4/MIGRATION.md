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

本次只整理迁移材料。新镜像的检查、适配、开机服务和整包烧录验证待下一轮完成。
