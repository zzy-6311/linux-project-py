"""Compare RKNN detections with held-out YOLO labels at fixed thresholds."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT.parent / 'v3/src'))
from rknn_runtime import RKModel
from validate640x384 import compare
from yolo_helpers import decode, preprocess

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    record = {}
    images = sorted(args.samples.glob('*.jpg'))
    if not images:
        raise ValueError('No labeled JPG samples')
    for size in ('320x192', '320x320', '640x384', '640x640'):
        width, height = map(int, size.split('x'))
        model = RKModel(ROOT/'weights'/size/'model-int8.rknn',
                        '/usr/lib/librknnrt.so', width, height, 1)
        rows = []
        try:
            for path in images:
                frame = cv2.imread(str(path))
                rgb, geometry = preprocess(frame, width, height)
                h, w = frame.shape[:2]
                labels = np.loadtxt(path.with_suffix('.txt'), ndmin=2)
                xy, wh = labels[:, 1:3], labels[:, 3:5]
                gt = np.column_stack((xy-wh/2, xy+wh/2)) * [w, h, w, h]
                outputs, _ = model.run(rgb)
                prediction = decode(outputs, width, height, geometry, .25)
                match = compare(np.column_stack((gt, np.ones(len(gt)))), prediction)
                for pair in match['pairs']:
                    pair.pop('score_error')
                    pair['center_error_original_px'] = pair.pop('center_error_input_px')
                rows.append(dict(id=path.stem, ground_truth=gt.tolist(),
                                 predictions=prediction.tolist(), **match))
        finally:
            model.close()
        pairs = [p for row in rows for p in row['pairs']]
        record[size] = dict(samples=rows, tp=sum(r['matched'] for r in rows),
                            fp=sum(r['extra'] for r in rows), fn=sum(r['missed'] for r in rows),
                            mean_iou=float(np.mean([p['iou'] for p in pairs])),
                            center_mean_original_px=float(np.mean([p['center_error_original_px'] for p in pairs])))
    with args.output.open('x', encoding='utf8') as stream:
        json.dump(dict(confidence=0.25, match_iou=0.5, models=record), stream, indent=2)

if __name__ == '__main__':
    main()
