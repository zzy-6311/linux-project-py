"""Feed cached video frames at a fixed rate and time only the RKNN path."""

import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

V4 = Path(__file__).resolve().parents[1]
V3 = V4.parent / 'v3'
sys.path.append(str(V3 / 'src'))
from io_variants import OptimizedRKModel
from rknn_runtime import snapshot
from yolo_helpers import decode_yolo, preprocess


def percentile_ms(nanoseconds):
    if not nanoseconds:
        return None
    return dict(zip(('p50', 'p95', 'p99'),
                    (np.percentile(nanoseconds, [50, 95, 99]) / 1e6).tolist()))


def replay(frames, models, fps, seconds):
    condition = threading.Condition()
    ready = threading.Barrier(len(models) + 1)
    pending = None
    stopped = False
    newest_output = -1
    samples = []
    dropped = []
    scheduler_skipped = []

    def worker(model):
        nonlocal pending, newest_output
        try:
            ready.wait(timeout=10)
            while True:
                with condition:
                    condition.wait_for(lambda: pending is not None or stopped)
                    if pending is None:
                        return
                    sequence, deadline, submitted = pending
                    pending = None
                started = time.monotonic_ns()
                _, timing = model.run(frames[sequence % len(frames)])
                finished = time.monotonic_ns()
                with condition:
                    published = sequence > newest_output
                    if published:
                        newest_output = sequence
                    samples.append(dict(sequence=sequence, deadline_ns=deadline,
                                        submitted_ns=submitted, started_ns=started,
                                        finished_ns=finished, published=published, **timing))
        except BaseException:
            ready.abort()
            raise

    tick_count = round(fps * seconds)
    with ThreadPoolExecutor(max_workers=len(models)) as executor:
        tasks = [executor.submit(worker, model) for model in models]
        ready.wait(timeout=10)
        epoch = time.monotonic_ns()
        end = epoch + round(tick_count * 1e9 / fps)
        sequence = 0
        try:
            while sequence < tick_count:
                deadline = epoch + round(sequence * 1e9 / fps)
                delay = deadline - time.monotonic_ns()
                if delay > 0:
                    time.sleep(delay / 1e9)
                with condition:
                    now = time.monotonic_ns()
                    current = min(tick_count, int((now - epoch) * fps / 1e9))
                    if current > sequence:
                        scheduler_skipped.extend(range(sequence, current))
                        sequence = current
                        if sequence == tick_count:
                            break
                        deadline = epoch + round(sequence * 1e9 / fps)
                    if pending is not None:
                        dropped.append(pending[0])
                    pending = (sequence, deadline, now)
                    condition.notify()
                sequence += 1
        finally:
            with condition:
                stopped = True
                condition.notify_all()
        for task in tasks:
            task.result()

    published = [s for s in samples if s['published']]
    assert len(samples) + len(dropped) + len(scheduler_skipped) == tick_count
    return dict(planned_fps=fps, duration_seconds=tick_count / fps,
                planned_frames=tick_count, submitted_frames=tick_count-len(scheduler_skipped),
                model_completions=len(samples), published_frames=len(published),
                published_within_window=sum(s['finished_ns'] < end for s in published),
                published_fps_in_window=sum(s['finished_ns'] < end for s in published)*fps/tick_count,
                out_of_order=len(samples)-len(published), dropped_frames=dropped,
                skipped_scheduler_frames=scheduler_skipped,
                model_ms=percentile_ms([round(s['call_ms'] * 1e6) for s in samples]),
                queue_ms=percentile_ms([s['started_ns']-s['submitted_ns'] for s in published]),
                publish_age_ms=percentile_ms([s['finished_ns']-s['deadline_ns'] for s in published]),
                samples=sorted(samples, key=lambda s: s['sequence']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', required=True, choices=('640x640', '640x384', '320x320', '320x192'))
    parser.add_argument('--instances', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--fps', type=float, default=120)
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--inputs', type=Path, default=V4 / 'data/video3-120frames.npz')
    parser.add_argument('--library', default='/usr/lib/librknnrt.so')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or not np.isfinite(args.fps) or min(args.fps, args.seconds) <= 0 or round(args.fps * args.seconds) < 1:
        parser.error('fps and seconds must define at least one finite test frame')
    if args.output.exists():
        raise FileExistsError(args.output)
    width, height = map(int, args.size.split('x'))
    model_path = V4 / 'weights' / args.size / 'model-int8.rknn'
    cv2.setNumThreads(1)
    with np.load(args.inputs, allow_pickle=False) as data:
        frames = [preprocess(frame, width, height)[0] for frame in data['frames']]
    if not frames:
        raise ValueError('NPZ does not contain any video frames')
    models = []
    masks = (1, 2, 4)[:args.instances]
    try:
        for mask in masks:
            model = OptimizedRKModel(model_path, args.library, width, height, mask, variant='prealloc')
            models.append(model)
            for i in range(20):
                outputs, _ = model.run(frames[i % len(frames)])
                if i == 0:
                    if not all(np.isfinite(output).all() for output in outputs):
                        raise ValueError('RKNN returned non-finite outputs during warmup')
                    decode_yolo(outputs, width, height, 0.25)
        start_environment = snapshot()
        result = replay(frames, models, args.fps, args.seconds)
        final_environment = snapshot()
        result.update(size=args.size, core_masks=masks, source_frame_count=len(frames),
                      model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                      inputs_sha256=hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
                      runtime=models[0].runtime_version, driver=models[0].driver_version,
                      start_environment=start_environment, final_environment=final_environment,
                      scope='Cached preprocessed RGB, paced replay, RKNN I/O+run. No video decode, preprocessing, box decode or display in the timed path.')
    finally:
        for model in models:
            model.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k not in (
        'samples', 'dropped_frames', 'skipped_scheduler_frames')}, indent=2))


if __name__ == '__main__':
    main()
