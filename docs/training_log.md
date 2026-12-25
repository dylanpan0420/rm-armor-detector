# 模型微调训练记录

> 本记录由 `src/train.py` 自动生成，所有权重均由官方 COCO 预训练权重 `weights/yolov8n.pt`
> 在自建红/蓝装甲板数据集上微调得到，未使用任何他人已训练的装甲板权重。

## 训练配置

- 基础权重：`weights/yolov8n.pt`（Ultralytics 官方 COCO 预训练）
- 数据集配置：`configs/data.yaml`（`0 = red_armor`，`1 = blue_armor`）
- 训练集 / 验证集 / 测试集：970 / 276 / 139 张（共 1385 张、2192 框）
- 设备：0
- epochs: 100 | patience: 20 | imgsz: 640 | batch: 16 | lr0: 0.01 | workers: 2
- mosaic: 0.5 | hsv_h: 0.005（几乎不扰动色相，避免红/蓝颜色标签被增强翻转）
- 优化器：auto | 学习率调度：cosine | 早停：启用
- 训练输出目录：`runs\detect\armor_v8n`
- 训练耗时：662.2 秒（约 11.0 分钟）

## val 集验证指标（最优权重 best.pt）

| 指标 | 数值 |
| --- | ---: |
| Precision (P) | 0.9610 |
| Recall (R) | 0.9214 |
| mAP50 | 0.9719 |
| mAP50-95 | 0.6982 |

分类别（训练中最后记录的 val 结果）：`red_armor` P=0.951 / R=0.909 / mAP50=0.968 / mAP50-95=0.707；`blue_armor` P=0.972 / R=0.934 / mAP50=0.976 / mAP50-95=0.686。

实际训练 91 轮后触发早停（patience=20），推理速度约 2.6 ms/张（验证阶段含前处理、推理、后处理）。

## 产出文件

- `weights/best.pt`：验证集 mAP 最优权重（从 `runs\detect\armor_v8n\weights\best.pt` 复制，6.3 MB）
- `runs/detect/armor_v8n/results.svg`：loss / mAP / Precision / Recall 曲线
- `runs/detect/armor_v8n/confusion_matrix.svg`：混淆矩阵
- `runs/detect/armor_v8n/BoxPR_curve.svg`：PR 曲线
- `runs/detect/armor_v8n/results.csv`：逐轮训练与验证指标
- `runs/detect/armor_v8n/args.yaml`：完整训练超参

> 微调前后在 test 集上的定量与定性对比见阶段 5（`src/eval_compare.py` 与 `results/compare/`）。
