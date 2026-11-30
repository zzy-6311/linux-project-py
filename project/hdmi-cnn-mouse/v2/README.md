# v2 · YOLO26n 输入尺寸选型

本版比较 320×320、320×192、256×256 和 256×160 四种尺寸。320×192 的验证集 mAP50 为 99.34%，接近 320×320 的 99.35%。同组本机测速中，320×192 的平均推理耗时为 15.80 ms，320×320 为 17.34 ms。综合检测效果和耗时，选定 320×192 进入板端验证。

| 测试分支 | 最佳 PT | 板端格式 |
| --- | --- | --- |
| 320×320 | `weights/320x320.pt` | |
| 320×192，入选 | `weights/320x192.pt` | `rknn/ball320x192-fp16.rknn`、`rknn/ball320x192-int8.rknn` |
| 256×256 | `weights/256x256.pt` | |
| 256×160 | `weights/256x160.pt` | |

320×192 的 FP16 和 INT8 均由 Toolkit2 2.3.2 转换，用于转换后对照。

- `compare_resolutions.py` 和 `rknn/convert.py` 保存选型和转换代码。复现实验需要从开发工程提供数据和依赖。

开发工程位于 `G:/python-project/linux-project/project/linux-hdmi-preview`。
