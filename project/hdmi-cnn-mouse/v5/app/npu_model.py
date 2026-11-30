"""Single-core RKNN 2.5 detector for the v4 application."""
import time

import cv2
import numpy as np

from io_variants import OptimizedRKModel
from yolo_helpers import decode, preprocess


class NPUModel:
    def __init__(self, path):
        self.model = OptimizedRKModel(path, '/usr/lib/librknnrt.so', 320, 192, 1,
                                      variant='prealloc')
        self.version = self.model.runtime_version
        self.last_ms = 0.0
        self.rgb_16_9 = np.full((192, 320, 3), 114, np.uint8)
        self.geometry_16_9 = dict(left=0, top=6, scale_xy=[1.0, 1.0],
                                 original_WH=[320, 180])

    def predict(self, image, confidence):
        started = time.perf_counter()
        if image.shape == (180, 320, 3) and image.dtype == np.uint8:
            # The video scaler already produced exactly the model's content area.
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB, dst=self.rgb_16_9[6:186])
            rgb, geometry = self.rgb_16_9, self.geometry_16_9
        else:
            rgb, geometry = preprocess(image, 320, 192)
        prepared = time.perf_counter()
        outputs, timing = self.model.run(rgb)
        inferred = time.perf_counter()
        self.last_timing = timing
        self.last_ms = timing['call_ms']
        boxes = decode(outputs, 320, 192, geometry, confidence)
        boxes = boxes[np.isfinite(boxes).all(axis=1)]
        result = np.column_stack((boxes, np.zeros(len(boxes), dtype=np.float32)))
        self.last_preprocess_ms = (prepared-started)*1000
        self.last_decode_ms = (time.perf_counter()-inferred)*1000
        return result

    def close(self):
        self.model.close()
