"""Select an advertised HDMI mode, then run the detector on the board."""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

from gst_support import input_mode

CONNECTOR = Path('/sys/class/drm/card0-HDMI-A-1')
SUMMARY = Path('/sys/kernel/debug/dri/0/summary')


def active_mode():
    text = SUMMARY.read_text()
    for port in re.split(r'(?m)^Video Port\d+:', text):
        if not re.search(r'Connector:\s*HDMI-A-1\b', port):
            continue
        match = re.search(r'Display mode:\s*(\d+)x(\d+)p\s*(\d+(?:\.\d+)?)', port)
        if match:
            return int(match[1]), int(match[2]), float(match[3])
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-mode', choices=('1920x1080-120', '1920x1200-120'),
                        default='1920x1080-120')
    parser.add_argument('--allow-custom-1080p120', action='store_true',
                        help='EDID 读不到时临时测试标准 1080p120 时序')
    args, application_args = parser.parse_known_args()
    width, height, refresh = map(int, re.split('[x-]', args.output_mode))
    if CONNECTOR.joinpath('status').read_text().strip() != 'connected':
        raise SystemExit('HDMI OUT 1 未识别到显示器')
    nodes = [p.parent.name for p in Path('/sys/class/video4linux').glob('video*/name')
             if p.read_text().strip() == 'stream_hdmirx']
    if len(nodes) != 1:
        raise SystemExit('未找到唯一 HDMI IN 设备')
    try:
        received_mode = input_mode('/dev/' + nodes[0])
    except (subprocess.SubprocessError, RuntimeError) as exc:
        raise SystemExit(f'HDMI IN 无有效输入，检查电脑输出模式：{exc}') from exc
    print(f'Detected HDMI IN {received_mode}', flush=True)
    if '--mouse-control' in application_args and not Path('/dev/zzy_mouse_bridge').exists():
        raise SystemExit('鼠标桥设备不存在，请先加载已验证的驱动')

    def selected():
        mode = active_mode()
        return mode and mode[:2] == (width, height) and abs(mode[2] - refresh) < .2

    setter = None
    try:
        if not selected():
            connector_id = CONNECTOR.joinpath('connector_id').read_text().strip()
            modes = subprocess.check_output(['modetest', '-M', 'rockchip', '-c'], text=True)
            block = re.search(r'(?ms)^' + re.escape(connector_id) + r'\s+\d+\s+connected\s+HDMI-A-1\b(.*?)(?:^\d+\s+\d+\s+\w+\s+|\Z)', modes)
            candidates = [] if not block else re.findall(
                r'(?m)^\s*#\d+\s+' + f'{width}x{height}' + r'\s+(\d+(?:\.\d+)?)\s+', block[1])
            timing = args.output_mode
            if not any(abs(float(rate)-refresh) < .2 for rate in candidates):
                if (args.allow_custom_1080p120 and timing == '1920x1080-120' and
                        not CONNECTOR.joinpath('edid').read_bytes()):
                    timing = '1920,2008,2052,2200,1080,1084,1089,1125-120'
                else:
                    raise SystemExit(f'显示器 EDID 未公布目标模式 {timing}')
            setter = subprocess.Popen(['modetest', '-M', 'rockchip', '-d', '-s',
                                       f'{connector_id}:{timing}'], stdin=subprocess.PIPE)
            deadline = time.monotonic() + 4
            while not selected() and setter.poll() is None and time.monotonic() < deadline:
                time.sleep(.1)
            if not selected() or setter.poll() is not None:
                raise SystemExit(f'DRM 未能保持目标模式 {args.output_mode}')
        print(f'Active HDMI OUT {active_mode()}', flush=True)
        return subprocess.call([sys.executable, '-B', '-u',
                                 str(Path(__file__).with_name('main.py')), *application_args])
    finally:
        if setter is not None and setter.poll() is None:
            setter.stdin.close()
            try:
                setter.wait(timeout=3)
            except subprocess.TimeoutExpired:
                setter.terminate()
                setter.wait(timeout=3)


if __name__ == '__main__':
    sys.exit(main())
