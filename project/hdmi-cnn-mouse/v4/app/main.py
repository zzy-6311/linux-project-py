#!/usr/bin/env python3
"""HDMI 输入/输出 + YOLO26 320 INT8 NPU 检测。运行在 RK3588，不需要桌面。"""
import argparse
import ctypes as C
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import signal
import threading
import time
import cv2  # 使用板子已有的无桌面 OpenCV，避免 pip GUI 版本依赖 X11
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # v1 根目录，不依赖启动时所在目录
from npu_model import NPUModel
from gst_support import Gst, GError, input_mode, input_format
from aim_control import AimControl


class GstMiniObject(C.Structure):
    # GStreamer 1.x 公共 ABI；来自 gstminiobject.h，避免猜测 PTS 字节偏移。
    _fields_ = [('type', C.c_size_t), ('refcount', C.c_int), ('lockstate', C.c_int),
                ('flags', C.c_uint), ('copy', C.c_void_p), ('dispose', C.c_void_p),
                ('free', C.c_void_p), ('priv_uint', C.c_uint), ('priv_pointer', C.c_void_p)]


class GstBuffer(C.Structure):
    _fields_ = [('mini_object', GstMiniObject), ('pool', C.c_void_p),
                ('pts', C.c_uint64), ('dts', C.c_uint64), ('duration', C.c_uint64),
                ('offset', C.c_uint64), ('offset_end', C.c_uint64)]

class GstMapInfo(C.Structure):
    _fields_ = [('memory', C.c_void_p), ('flags', C.c_int),
                ('data', C.POINTER(C.c_uint8)), ('size', C.c_size_t),
                ('maxsize', C.c_size_t), ('user_data', C.c_void_p * 4),
                ('reserved', C.c_void_p * 4)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=str(PROJECT_ROOT / 'weights' / '320x192' / 'model-int8.rknn'))
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--ai-rate', type=int, default=120, help='检测分支最高采集帧率')
    parser.add_argument('--hud-rate', type=int, choices=range(1, 121), default=15,
                        metavar='1-120', help='叠加层检查更新的频率上限')
    parser.add_argument('--duration', type=float, default=0, help='0 表示持续运行')
    parser.add_argument('--mouse-control', action='store_true', help='后退侧键切换 AI 开关，启动仍为 OFF')
    parser.add_argument('--direct-bgr', action='store_true', help='对紧凑 BGR 采集帧直接做 OpenCV 缩放')
    parser.add_argument('--rga-lib', type=Path, help='通过 DMA-BUF 使用 RGA 做双线性缩放')
    parser.add_argument('--no-videorate', action='store_true', help='源帧率不超过检测上限时跳过 videorate')
    parser.add_argument('--scale-method', choices=('bilinear', 'nearest-neighbour'), default='bilinear')
    parser.add_argument('--profile', action='store_true', help='退出时输出逐帧分段延迟统计')
    # 来自本机 Aimlabs 的 lookVertFov、lookIncrement 和 mouseSensitivity。
    # 改游戏灵敏度/FOV 后需同步参数，并重新验证实际命中。
    parser.add_argument('--vfov', type=float, default=70.5328004329168)
    parser.add_argument('--yaw', type=float, default=0.070, help='每个鼠标计数对应的水平角度')
    parser.add_argument('--pitch', type=float, default=0.070, help='每个鼠标计数对应的垂直角度')
    args = parser.parse_args()
    if not 0 < args.conf < 1 or not 1 <= args.ai_rate <= 120 or args.duration < 0:
        parser.error('参数范围错误')
    if args.profile and not args.duration:
        parser.error('--profile 需要指定有限的 --duration')
    instance = open('/tmp/zzy-hdmi-pt.lock', 'w')
    fcntl.flock(instance, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cv2.setNumThreads(1)
    model = NPUModel(args.model)
    model.predict(np.zeros((180, 320, 3), np.uint8), args.conf)
    nodes = [p.parent.name for p in Path('/sys/class/video4linux').glob('video*/name')
             if p.read_text().strip() == 'stream_hdmirx']
    if len(nodes) != 1:
        raise RuntimeError('未找到唯一 HDMI 输入设备')
    device = '/dev/' + nodes[0]
    iw, ih, hz = input_mode(device)
    fmt = input_format(device)
    # Direct mapping only supports tightly packed BGR24. Other formats keep the v1 pipeline.
    direct_bgr = (args.direct_bgr or bool(args.rga_lib)) and fmt == 'BGR' and (iw * 3) % 4 == 0
    if args.rga_lib and not direct_bgr:
        raise RuntimeError('RGA 路径要求紧凑 BGR 输入')
    summary = Path('/sys/kernel/debug/dri/0/summary').read_text()
    mode = re.search(r'Connector:HDMI-A-1[\s\S]*?Display mode:\s*(\d+)x(\d+)p', summary)
    if not mode:
        raise RuntimeError('HDMI OUT 未启用')
    ow, oh = int(mode[1]), int(mode[2])
    scale = min(ow/iw, oh/ih)
    vw, vh = round(iw*scale), round(ih*scale)
    vx, vy = (ow-vw)//2, (oh-vh)//2
    scale = min(320/iw, 192/ih)
    sw, sh = max(4, round(iw*scale/4)*4), max(4, round(ih*scale/4)*4)
    gst = Gst()
    pull = gst.bind(gst.app, 'gst_app_sink_try_pull_sample', C.c_void_p, [C.c_void_p, C.c_uint64])
    get_buffer = gst.bind(gst.gst, 'gst_sample_get_buffer', C.c_void_p, [C.c_void_p])
    get_segment = gst.bind(gst.gst, 'gst_sample_get_segment', C.c_void_p, [C.c_void_p])
    to_running = gst.bind(gst.gst, 'gst_segment_to_running_time', C.c_uint64,
                          [C.c_void_p, C.c_int, C.c_uint64])
    running_now = gst.bind(gst.gst, 'gst_element_get_current_running_time', C.c_uint64, [C.c_void_p])
    extract = gst.bind(gst.gst, 'gst_buffer_extract', C.c_size_t,
                       [C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t])
    map_buffer = gst.bind(gst.gst, 'gst_buffer_map', C.c_int,
                          [C.c_void_p, C.POINTER(GstMapInfo), C.c_int])
    unmap_buffer = gst.bind(gst.gst, 'gst_buffer_unmap', None,
                            [C.c_void_p, C.POINTER(GstMapInfo)])
    if args.rga_lib:
        allocators = C.CDLL('libgstallocators-1.0.so.0')
        rga = C.CDLL(str(args.rga_lib.resolve()))
        memory_count = gst.bind(gst.gst, 'gst_buffer_n_memory', C.c_uint, [C.c_void_p])
        peek_memory = gst.bind(gst.gst, 'gst_buffer_peek_memory', C.c_void_p, [C.c_void_p, C.c_uint])
        memory_size = gst.bind(gst.gst, 'gst_memory_get_sizes', C.c_size_t,
                               [C.c_void_p, C.POINTER(C.c_size_t), C.c_void_p])
        is_dmabuf = gst.bind(allocators, 'gst_is_dmabuf_memory', C.c_int, [C.c_void_p])
        get_dma_fd = gst.bind(allocators, 'gst_dmabuf_memory_get_fd', C.c_int, [C.c_void_p])
        rga_resize = gst.bind(rga, 'resize_bgr_dmabuf', C.c_int,
                              [C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_int, C.c_int])
        rga_success = rga.resize_bgr_success()
    fd = os.open('/dev/dri/card0', os.O_RDWR | os.O_CLOEXEC)
    pipeline = source = sink = bus = ai = worker = controller = None
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    lock = threading.Lock()
    detection_ready = threading.Event()
    shared = {'count': 0, 'boxes': [], 'at': 0.0, 'ms': 0.0, 'npu_ms': 0.0, 'error': None,
              'stale_frames': 0, 'capture_age_ms': 0.0, 'fence_checks': 0, 'fence_gap_ms': None}
    control = None
    # 视频直接通过 DMA-BUF 交给显示控制器。CPU 仅处理缩小的检测画面。
    # 两条分支都只保留最新帧，推理慢时不会积压视频。
    scale_chain = '' if direct_bgr else (
        f'videoscale n-threads=4 method={args.scale_method} ! video/x-raw,format={fmt},width={sw},height={sh},pixel-aspect-ratio=1/1 ! '
        'videoconvert ! video/x-raw,format=BGR ! ')
    rate_chain = '' if args.no_videorate and hz <= args.ai_rate else (
        f'videorate drop-only=true max-rate={args.ai_rate} ! ')
    kms_info = subprocess.check_output(['gst-inspect-1.0', 'kmssink'], text=True)
    kms_extra = ' '.join(setting for setting in ('fullscreen=true', 'sync-mode=none')
                         if re.search(r'^  ' + setting.split('=')[0] + r'\s+:', kms_info, re.M))
    description = (
        f'v4l2src device={device} io-mode=dmabuf ! '
        f'video/x-raw,format={fmt},width={iw},height={ih},framerate={round(hz*100)}/100 ! tee name=t '
        't. ! queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 leaky=downstream ! '
        f'kmssink name=video fd={fd} connector-id=219 plane-id=59 '
        f'{kms_extra} sync=false skip-vsync=true '
        'plane-properties="props,zpos=(uint)0,COLOR_ENCODING=(uint)1,COLOR_RANGE=(uint)0" '
        't. ! queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream ! '
        f'{rate_chain}'
        f'{scale_chain}'
        'appsink name=ai max-buffers=1 drop=true sync=false wait-on-eos=false '
        'appsrc name=overlay is-live=true format=time do-timestamp=true block=false max-buffers=1 leaky-type=downstream '
        f'caps="video/x-raw,format=BGRA,width={ow},height={oh},framerate={args.hud_rate}/1" ! '
        f'kmssink name=hud fd={fd} connector-id=219 plane-id=196 '
        f'{kms_extra} sync=false skip-vsync=true plane-properties="props,zpos=(uint)2"'
    )

    timings = []

    def infer():
        image = np.empty((sh, sw, 3), np.uint8)
        no_time = (1 << 64)-1
        try:
            while not stop.is_set():
                snapshot = control.state() if control else None
                pull_start = time.monotonic()
                sample = pull(ai, 200_000_000)
                if not sample:
                    continue
                at = time.monotonic()
                mapped_ms = resize_ms = unmap_ms = 0.0
                try:
                    buf = get_buffer(sample)
                    pts = GstBuffer.from_address(buf).pts
                    segment = get_segment(sample)
                    frame_time = to_running(segment, 3, pts) if segment and pts != no_time else no_time
                    now_time = running_now(pipeline)
                    if no_time in (frame_time, now_time):
                        raise RuntimeError('采集时间戳不可用，已停止自动控制')
                    frame_age = (now_time-frame_time)/1e6
                    if frame_age < -100:
                        raise RuntimeError('采集时间戳与管线时钟不一致')
                    if args.rga_lib:
                        if memory_count(buf) != 1:
                            raise RuntimeError('RGA 路径要求单块 DMA-BUF')
                        mem = peek_memory(buf, 0)
                        offset = C.c_size_t()
                        if not is_dmabuf(mem) or memory_size(mem, C.byref(offset), None) != iw*ih*3 or offset.value:
                            raise RuntimeError('RGA 路径要求无偏移的紧凑 BGR DMA-BUF')
                        scale_start = time.monotonic()
                        rc = rga_resize(get_dma_fd(mem), iw, ih, image.ctypes.data, sw, sh)
                        resize_ms = (time.monotonic()-scale_start)*1000
                        if rc != rga_success:
                            raise RuntimeError(f'RGA 缩放失败，状态 {rc}')
                    elif direct_bgr:
                        mapped = GstMapInfo()
                        map_start = time.monotonic()
                        if not map_buffer(buf, C.byref(mapped), 1):
                            raise RuntimeError('无法映射采集缓冲区')
                        map_end = time.monotonic()
                        try:
                            if mapped.size != iw * ih * 3:
                                raise RuntimeError(f'采集帧不是紧凑 BGR，长度为 {mapped.size}')
                            source_image = np.ctypeslib.as_array(mapped.data, shape=(mapped.size,)).reshape(ih, iw, 3)
                            cv2.resize(source_image, (sw, sh), dst=image, interpolation=cv2.INTER_LINEAR)
                            del source_image
                        finally:
                            resize_end = time.monotonic()
                            unmap_buffer(buf, C.byref(mapped))
                            unmap_end = time.monotonic()
                        mapped_ms = (map_end-map_start)*1000
                        resize_ms = (resize_end-map_end)*1000
                        unmap_ms = (unmap_end-resize_end)*1000
                    elif extract(buf, 0, C.c_void_p(image.ctypes.data), image.nbytes) != image.nbytes:
                        raise RuntimeError('图像长度异常')
                finally:
                    gst.mini_unref(sample)
                prepared_at = time.monotonic()
                boxes = model.predict(image, args.conf)
                if len(boxes):
                    boxes[:, [0, 2]] = boxes[:, [0, 2]] / sw * vw + vx
                    boxes[:, [1, 3]] = boxes[:, [1, 3]] / sh * vh + vy
                finished_at = time.monotonic()
                if args.profile:
                    timings.append(dict(pull_wait=(at-pull_start)*1000, age_at_pull=frame_age,
                                        map=mapped_ms, resize=resize_ms, unmap=unmap_ms,
                                        prepare=(prepared_at-at)*1000, rknn=model.last_ms,
                                        rknn_run=model.last_timing['rknn_run_ms'],
                                        rknn_io=model.last_ms-model.last_timing['rknn_run_ms'],
                                        rgb_letterbox=model.last_preprocess_ms, decode_boxes=model.last_decode_ms,
                                        model_other=(finished_at-prepared_at)*1000-model.last_ms,
                                        age_at_result=(running_now(pipeline)-frame_time)/1e6))
                with lock:
                    shared.update(count=shared['count']+1, boxes=boxes.tolist(), at=at,
                                  ms=(time.monotonic()-at)*1000, npu_ms=model.last_ms,
                                  capture_age_ms=round(frame_age, 2),
                                  frame_time=frame_time, control_state=snapshot,
                                  capture_to_result_ms=(running_now(pipeline)-frame_time)/1e6)
                detection_ready.set()
        except Exception as exc:
            with lock: shared['error'] = str(exc)

    def drive_mouse():
        last_count = 0
        generation = None
        fence = 0
        try:
            while not stop.is_set():
                if not detection_ready.wait(0.1):
                    continue
                detection_ready.clear()
                with lock:
                    result = dict(shared)
                if result['count'] == last_count:
                    continue
                last_count = result['count']
                state = control.state()
                if state['generation'] != generation:
                    generation = state['generation']
                    fence = running_now(pipeline)
                if not state['active']:
                    continue
                frame_time = result['frame_time']
                now_time = running_now(pipeline)
                if (result['control_state']['generation'] != generation or
                        frame_time < fence or not 0 <= now_time-frame_time <= 120_000_000):
                    with lock:
                        shared['stale_frames'] += 1
                    continue
                if control.act(result['boxes'], state, stop):
                    fence = running_now(pipeline)
                    with lock:
                        shared['fence_checks'] += 1
                        shared['fence_gap_ms'] = round((fence-frame_time)/1e6, 2)
        except Exception as exc:
            with lock:
                shared['error'] = str(exc)

    try:
        if args.mouse_control:
            control = AimControl((vx, vy, vw, vh), vfov=args.vfov, yaw=args.yaw, pitch=args.pitch)
            print('AIM ready: AUTO OFF; press BTN_SIDE once to toggle. FOV/sensitivity require hit validation.', flush=True)
        print(json.dumps({'backend': 'RKNN NPU INT8', 'runtime': model.version, 'input': [iw, ih, hz],
                          'output': [ow, oh], 'fit': [vx, vy, vw, vh], 'direct_bgr': direct_bgr,
                          'rga': bool(args.rga_lib), 'videorate': bool(rate_chain)}), flush=True)
        error = C.POINTER(GError)()
        pipeline = gst.parse(description.encode(), C.byref(error))
        if error:
            message = error.contents.message.decode(errors='replace'); gst.error_free(error)
            raise RuntimeError(message)
        source, sink, ai = [gst.by_name(pipeline, n) for n in (b'overlay', b'video', b'ai')]
        bus = gst.bus(pipeline)
        if not all((pipeline, source, sink, ai, bus)):
            raise RuntimeError('GStreamer 元件创建失败')
        if gst.state(pipeline, 4) == 0:
            gst.check(bus)
            raise RuntimeError('HDMI 启动失败')
        worker = threading.Thread(target=infer, daemon=True)
        worker.start()
        if control:
            controller = threading.Thread(target=drive_mouse, daemon=True)
            controller.start()
        start = last = last_video = time.monotonic()
        prev_video = prev_ai = change_video = 0
        hud_submits = prev_hud = 0
        video_fps = ai_fps = hud_fps = 0.0
        last_active = None
        previous_overlay = None
        base = np.zeros((oh, ow, 4), np.uint8)
        base[:, :, 3] = 255
        base[vy:vy+vh, vx:vx+vw, 3] = 0
        while not stop.is_set():
            now = time.monotonic()
            if args.duration and now-start >= args.duration: break
            gst.check(bus)
            stats = gst.stats(sink)
            count = stats.get('rendered', 0)
            if count != change_video: change_video, last_video = count, now
            if now-last_video > 10: raise RuntimeError('HDMI 视频停止超过 10 秒')
            with lock: result = dict(shared)
            mouse_state = control.state() if control else {'active': 0}
            if mouse_state['active'] != last_active:
                last_active = mouse_state['active']
                print(f'AIM switch: {"ON" if last_active else "OFF"}', flush=True)
            if result['error']: raise RuntimeError(result['error'])
            age = now-result['at'] if result['at'] else 999
            if now-start > 60 and age > 30: raise RuntimeError('模型没有持续产生结果')
            if now-last >= 1:
                video_fps = (count-prev_video)/(now-last)
                ai_fps = (result['count']-prev_ai)/(now-last)
                hud_fps = (hud_submits-prev_hud)/(now-last)
                print(json.dumps({'video_fps': round(video_fps, 2), 'ai_fps': round(ai_fps, 2),
                                  'hud_submit_fps': round(hud_fps, 2),
                                  'detect_ms': round(result['ms'], 2), 'npu_ms': round(result['npu_ms'], 2), 'result_age_ms': round(age*1000),
                                  'balls': len(result['boxes']), 'auto': mouse_state['active'],
                                  'capture_to_result_ms': result.get('capture_to_result_ms'),
                                  **{k: result[k] for k in ('capture_age_ms','stale_frames','fence_checks','fence_gap_ms')},
                                  'shots': control.shots if control else 0, **stats}), flush=True)
                last, prev_video, prev_ai = now, count, result['count']
                prev_hud = hud_submits
            boxes = ()
            if age < max(0.5, min(2, result['ms']/1000*2+0.2)):
                boxes = tuple((round(x1), round(y1), round(x2), round(y2), round(confidence, 2))
                              for x1, y1, x2, y2, confidence, _ in result['boxes'])
            overlay = (boxes, last, mouse_state['active'], control.last_action if control else None)
            if overlay != previous_overlay:
                canvas = base.copy()
                for x1, y1, x2, y2, confidence in boxes:
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (60, 255, 60, 255), 2)
                    cv2.drawMarker(canvas, ((x1+x2)//2, (y1+y2)//2), (0, 230, 255, 255), cv2.MARKER_CROSS, 14, 2)
                    cv2.putText(canvas, f'ball {confidence:.2f}', (x1, max(24, y1-7)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 255, 60, 255), 2)
                cv2.rectangle(canvas, (12, 12), (min(ow-12, 1280), 172), (0, 0, 0, 255), -1)
                lines = [f'HDMI {iw}x{ih}@{hz:g} -> {ow}x{oh} | aspect preserved',
                         f'VIDEO: {video_fps:.1f} FPS | NPU: {ai_fps:.1f} FPS | HUD: {hud_fps:.1f} FPS',
                         f'YOLO26n 320x192 / NPU INT8 | balls: {len(result["boxes"])} | result age: {age*1000:.0f} ms'
                         if result['at'] else 'YOLO26n 320x192 / NPU INT8 | waiting for detection',
                         f'AUTO: {"ON" if mouse_state["active"] else "OFF"} | rear side button toggles | {control.last_action}'
                         if control else 'AUTO: disabled (preview only)']
                for i, line in enumerate(lines):
                    cv2.putText(canvas, line, (28, 43+36*i), cv2.FONT_HERSHEY_SIMPLEX, 0.76, (255, 255, 255, 255), 1)
                buf = gst.alloc(None, canvas.nbytes, None)
                if not buf: raise MemoryError('Overlay allocation failed')
                if gst.fill(buf, 0, C.c_void_p(canvas.ctypes.data), canvas.nbytes) != canvas.nbytes:
                    gst.mini_unref(buf); raise RuntimeError('Overlay copy failed')
                if gst.push(source, buf) != 0: raise RuntimeError('Overlay push failed')
                hud_submits += 1
                previous_overlay = overlay
            stop.wait(max(0, 1/args.hud_rate-(time.monotonic()-now)))
    finally:
        stop.set()
        detection_ready.set()
        if controller:
            controller.join(2)
        if control: control.cancel()
        if pipeline: gst.state(pipeline, 1)
        if worker: worker.join(10)
        if (worker and worker.is_alive()) or (controller and controller.is_alive()): os._exit(1)
        if timings:
            # Ignore warm-up from the first second when possible.
            rows = timings[120:] or timings
            print(json.dumps({'profile_frames': len(rows), 'profile_ms': {
                key: dict(zip(('p50', 'p95'), np.percentile([row[key] for row in rows], [50, 95]).tolist()))
                for key in rows[0]}}), flush=True)
        if control: control.close()
        for ref in (bus, sink, source, ai, pipeline):
            if ref: gst.unref(ref)
        os.close(fd)
        instance.close()
        model.close()


if __name__ == '__main__':
    main()

