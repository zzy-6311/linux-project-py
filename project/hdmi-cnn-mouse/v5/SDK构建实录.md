# RK3588 v5 · Debian 13 镜像构建实录

目标是沿用已验证的 SDK 启动链，将 v5 运行文件、鼠标驱动和开机配置写入 Debian 13 ARM64 根文件系统，再打包成独立的 Rockchip 烧录镜像。

本文件按阶段保留执行环境、实际命令、关键输出和结果。应用移植过程见 [MIGRATION.md](MIGRATION.md)，发布素材见 [README.md](README.md)。

## 1. 挂载 SDK 虚拟盘并核对工具

### ① 在 Windows 接入虚拟盘

此前从普通 PowerShell 发起挂载时返回 `E_ACCESSDENIED`。随后在管理员 PowerShell 完成接入。

```powershell
wsl --mount --vhd 'H:\wsl\rk3588-ext4.vhdx' --bare
```

后续用 `lsblk` 看到了新增的 150 GiB ext4 设备。这里的 `--bare` 负责接入虚拟块设备，Linux 文件系统挂载由下一步完成。

### ② 在 Ubuntu 24.04 按 UUID 挂载

以下命令在 Windows PowerShell 执行。

```powershell
wsl -d Ubuntu-24.04 -u root -- lsblk -o NAME,SIZE,FSTYPE,UUID,MOUNTPOINTS
wsl -d Ubuntu-24.04 -u root -- mkdir -p /mnt/rk3588
wsl -d Ubuntu-24.04 -u root -- mount -U 68f2291e-d9f7-4c41-80c6-0d0511aa6338 /mnt/rk3588
wsl -d Ubuntu-24.04 -u root -- findmnt -M /mnt/rk3588 -o TARGET,SOURCE,FSTYPE,UUID
wsl -d Ubuntu-24.04 -u root -- df -h /mnt/rk3588
```

实际输出如下。设备名可能随 WSL 重启变化，重新挂载时以 UUID 为准。

```text
TARGET      SOURCE   FSTYPE UUID
/mnt/rk3588 /dev/sde ext4   68f2291e-d9f7-4c41-80c6-0d0511aa6338
Filesystem      Size  Used Avail Use% Mounted on
/dev/sde        147G   23G  117G  17% /mnt/rk3588
```

### ③ 检查 SDK 打包工具

```powershell
$tools = '/mnt/rk3588/atk_dlrk3588_linux6.12/tools/linux/Linux_Pack_Firmware/rockdev'
wsl -d Ubuntu-24.04 -u root -- ls -lh "$tools/afptool" "$tools/rkImageMaker" "$tools/rk3588-package-file"
```

实际确认 `afptool`、`rkImageMaker` 和 `rk3588-package-file` 均存在。此步只核对文件，工具调用结果在打包阶段记录。

### ④ 核对 Debian 基线和 v5 素材

```powershell
Get-FileHash -LiteralPath 'D:/linux/sdk编译包/分体包/debian-rootfs.img' -Algorithm SHA256
$v5 = 'G:/python-project/linux-project/linux-project-py/project/hdmi-cnn-mouse/v5'
Get-Content "$v5/portable.sha256" | ForEach-Object {
    $hash, $relative = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath "$v5/$relative" -ErrorAction Stop).Hash -ne $hash) {
        throw "SHA-256 mismatch: $relative"
    }
}
```

- 基线 `debian-rootfs.img` 为 1 GiB，SHA-256 为 `d8275f1d8cd97e5ccb5c088b64ea9a7443f5f4b3a4bda930aa008ebb7c014c98`。
- v5 清单中的 21 个文件均通过校验。
- 上一轮环境检查已确认 WSL 有 `e2fsck`、`resize2fs`、`rsync` 和 `qemu-aarch64-static`，且 `qemu-aarch64` 的 binfmt 注册处于启用状态。

## 2. 制作 Debian 根文件系统副本

构建工作目录放在 WSL 自带的 ext4 上，SDK 虚拟盘用于读取原打包工具。以下为 Ubuntu 24.04 内以 root 执行的命令。

```bash
w=/home/zzy/v5-image-build
mkdir -p "$w/root"
cp --sparse=always '/mnt/d/linux/sdk编译包/分体包/debian-rootfs.img' "$w/rootfs.img"
truncate -s 4G "$w/rootfs.img"
e2fsck -f -p "$w/rootfs.img"
resize2fs "$w/rootfs.img"
mount -o loop "$w/rootfs.img" "$w/root"
chroot "$w/root" /bin/true
df -h "$w/root"
```

副本通过文件系统检查，扩容至 4 GiB，初始使用约 491 MiB。ARM64 chroot 可执行。

## 3. 安装依赖、部署文件及开机服务

在副本里临时配置 DNS，用 `policy-rc.d` 阻止软件包安装时启动服务，再挂载 `/dev` 和 `/proc` 供 chroot 使用。

```bash
r=/home/zzy/v5-image-build/root
v=/mnt/g/python-project/linux-project/linux-project-py/project/hdmi-cnn-mouse/v5
cat /etc/resolv.conf > "$r/etc/resolv.conf"
printf '#!/bin/sh\nexit 101\n' > "$r/usr/sbin/policy-rc.d"
chmod 755 "$r/usr/sbin/policy-rc.d"
mount --bind /dev "$r/dev"
mount -t proc proc "$r/proc"
chroot "$r" env DEBIAN_FRONTEND=noninteractive apt-get update
chroot "$r" env DEBIAN_FRONTEND=noninteractive apt-get -y --no-install-recommends install \
  python3 python3-opencv python3-numpy gstreamer1.0-tools gstreamer1.0-plugins-base \
  gstreamer1.0-plugins-good gstreamer1.0-plugins-bad v4l-utils libdrm-tests
```

应用和权重写入 `/opt/hdmi-v4/`，overlay 合入根目录，模块按 6.12.69 安装。

```bash
install -d "$r/opt/hdmi-v4"
rsync -r --chmod=D755,F644 "$v/app" "$v/weights" "$r/opt/hdmi-v4/"
rsync -r --chmod=D755,F644 "$v/rootfs-overlay/" "$r/"
chmod 755 "$r/usr/local/libexec/hdmi-v5-edid" "$r/usr/local/libexec/hdmi-v5-start" "$r/usr/lib/librknnrt.so"
install -Dm644 "$v/driver/zzy_mouse_bridge.ko" "$r/lib/modules/6.12.69/extra/zzy_mouse_bridge.ko"
depmod -b "$r" 6.12.69
systemctl --root="$r" enable hdmi-v5.service
```

`hdmi-v5-edid.service` 定位接收设备并写入、回读 EDID。`hdmi-v5.service` 等 OTG 枚举并开启透传，再启动包含鼠标控制的应用。条件未满足时每 3 秒重试。串口自动登录由 `serial-getty@ttyFIQ0` 的 drop-in 配置。模块依赖已生成，应用服务已启用。

离线验收通过。Python 可导入 OpenCV 4.10.0、NumPy 2.2.4 并加载 RKNN Runtime。GStreamer 能找到 `v4l2src`、`kmssink`、`appsink` 和 `videoscale`。确认目标系统存在 `zzy`，镜像内的部署文件通过 SHA-256 校验，两个新增 systemd 单元通过离线检查。APT 的下载缓存和安装时的临时 DNS、`policy-rc.d` 已清理。

## 4. SDK 打包及镜像校验

安装完成后根文件系统实际使用约 1.8 GiB。卸载工作挂载，将 ext4 收到 3.5 GiB，给分区包和外层固件的尺寸留出余量。`parameter.txt` 沿用原来的 `rootfs:grow` 布局。

```bash
w=/home/zzy/v5-image-build
umount "$w/root/proc"
umount "$w/root/dev"
umount "$w/root"
e2fsck -f -p "$w/rootfs.img"
resize2fs "$w/rootfs.img" 3584M
truncate -s 3584M "$w/rootfs.img"
e2fsck -fn "$w/rootfs.img"
```

打包目录为 `$w/pack`。沿用 SDK 的 `afptool`、`rkImageMaker` 和 `rk3588-package-file`。分体文件沿用旧版，`Image/rootfs.img` 指向新副本。

```bash
src='/mnt/d/linux/sdk编译包/分体包'
for f in MiniLoaderAll.bin parameter.txt uboot.img misc.img boot.img recovery.img oem.img userdata.img; do
  ln -sfn "$src/$f" "$w/pack/Image/$f"
done
ln -sfn "$w/rootfs.img" "$w/pack/Image/rootfs.img"
cd "$w/pack"
./afptool -pack ./ Image/update.img
./rkImageMaker -RK3588 Image/MiniLoaderAll.bin Image/update.img update-v5.img -os_type:androidos
```

两个 v2.29 工具均报告打包成功。rootfs 为 3,758,096,384 字节，SHA-256 为 `9a7113111c94ebb85cdebf7d2417296988ee5c6577c33752e7c2d492b815ab8a`。固件为 3,878,472,266 字节，SHA-256 为 `25c1b9c304642ea85bcc9fc3322594728881caeb961f0002c1eff3372e42376c`。

### ① 解包比对

```bash
mkdir -p "$w/verify/outer" "$w/verify/inner"
./rkImageMaker -unpack update-v5.img "$w/verify/outer"
./afptool -unpack "$w/verify/outer/firmware.img" "$w/verify/inner"
cmp "$w/rootfs.img" "$w/verify/inner/rootfs.img"
cmp Image/MiniLoaderAll.bin "$w/verify/outer/boot.bin"
for f in parameter.txt MiniLoaderAll.bin uboot.img misc.img boot.img recovery.img oem.img userdata.img; do
  cmp "Image/$f" "$w/verify/inner/$f"
done
```

两层解包均通过，提取出的 rootfs、Loader 和其他分体文件逐字节匹配输入。

### ② 导出烧录文件

```bash
out='/mnt/d/linux/sdk编译包/atk_dlrk3588_debian13_hdmi_v5_update.img'
cp update-v5.img "$out.partial"
printf '%s  %s\n' 25c1b9c304642ea85bcc9fc3322594728881caeb961f0002c1eff3372e42376c "$out.partial" | sha256sum -c -
mv -n "$out.partial" "$out"
```

D 盘首版副本校验通过，文件名为 `atk_dlrk3588_debian13_hdmi_v5_update.img`。最终发布使用下文的 HPD 修复版。

## 5. 烧录与冷启动验收

验收时保持 HDMI 和 OTG 接线，烧录后断电重启，核对串口是否直接登录 `zzy`。查看 `journalctl -b -u hdmi-v5-edid.service -u hdmi-v5.service`，并确认 Windows 枚举的 EDID、RK3588 实际收到的时序、推理和 USB 透传。视频帧率与 HUD 更新频率分别记录。

### 首次上板反馈与 HDMI 冷启动复测

串口已自动登录 zzy。经串口联网后用 SSH 检查本次启动，hdmi-v5-edid 和 hdmi-v5 都处于 active。内核在开机后 5.13 秒记录 1080p60，EDID 服务在 6.17 秒才写入 RKP3589。V4L2 回读的 SHA-256 与打包的 EDID 一致，但 Windows 仍枚举 RKP3588，当前 HDMI IN 仍为 1080p60。应用日志记录 HDMI OUT 曾设为 1080p120。冷启动 HDMI IN 的 120 Hz 协商未通过。需要在 HDMI RX 首次向电脑公布 EDID 前加载 RKP3589，再做保持接线的断电验证。

### 板端修复试验

在测试板备份 /usr/local/libexec/hdmi-v5-edid 到 /var/backups/hdmi-v5-edid-before-hpd。保持 HDMI 接线，通过 HDMI RX 的 status 节点拉低 HPD，等待 6 秒后写入并回读 RKP3589 EDID，再等 6 秒后恢复 HPD。手工试验和把相同顺序写入板端开机脚本后的软件重启，均实测锁定 1920×1080p120，Windows 枚举为 RKP3589。此试验尚未同步到 SDK，待保持接线的断电冷启动验收。复测时 USB OTG 未枚举，应用服务在等待 USB。

### 保持接线的断电验证与 HPD 修复版

断电上电后，约在本次开机第 17.21 秒恢复 HPD。Windows 枚举 RKP3589，板端实测 1920×1080p120，像素时钟 297.008 MHz。USB OTG 当时未连接，应用等待 USB 枚举。此次在板子上验证的是修复脚本和 HDMI 冷启动协商。

从板端取回实测脚本，同步到 v5 的 rootfs-overlay，并更新 25 项文件校验清单。脚本的 SHA-256 为 eeba002bfc7fad9a155e448da0db1f6e5ef8f18e4e3e922d267e72b4766cbfcb。

以已检查的 v5 根镜像为基线，复制后更新脚本，再沿用原 SDK 分区表、启动链和打包工具。以下命令在 WSL 中以 root 执行，w 为 /home/zzy/v5-hpd-build，v 为 v5 发布目录的 /mnt/g 路径。

```bash
cp --sparse=always /home/zzy/v5-image-build/rootfs.img "$w/rootfs.img"
mount -o loop "$w/rootfs.img" "$w/root"
rel=usr/local/libexec/hdmi-v5-edid
install -m755 "$v/rootfs-overlay/$rel" "$w/root/$rel"
cmp "$v/rootfs-overlay/$rel" "$w/root/$rel"
dash -n "$w/root/$rel"
umount "$w/root"
e2fsck -fn "$w/rootfs.img"

cd "$w/pack"
./afptool -pack ./ Image/update.img
./rkImageMaker -RK3588 Image/MiniLoaderAll.bin Image/update.img update-hpd.img -os_type:androidos
```

修复版根文件系统通过 e2fsck。固件通过两层解包，rootfs、Loader 和其余分区与本次打包输入逐字节匹配。G 盘交付副本校验通过。

- 产物 atk_dlrk3588_debian13_hdmi_v5_hpd_update.img，3,878,472,266 字节
- SHA-256 4b62d2b523a50cd32a92640e16ef90c3e73028df2248d00bb42bbba124878921
- rootfs SHA-256 1d170ebdafa0adc9eccae57ef790ed80b90516ee87da7e8c2ae2c8e51968c844
- 最终验收。用户烧录 HPD 修复版并完成板端整体验收，反馈未发现问题。以该镜像作为 v5 最终发布版本。
