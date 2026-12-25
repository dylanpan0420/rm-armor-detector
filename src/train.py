# -*- coding: utf-8 -*-
"""基于官方 COCO 预训练权重 yolov8n.pt 微调红/蓝装甲板检测模型。

合规要点：只加载官方 yolov8n.pt，不使用任何他人已训练的装甲板权重。
类别：0 = red_armor，1 = blue_armor（数据集见 configs/data.yaml）。

关键设置：hsv_h=0.005（几乎不扰动色相），避免颜色增强把红/蓝灯条互相翻转，
因为本项目直接用类别输出完成红蓝颜色分类。

用法（VS Code 集成终端 PowerShell）：
    & "D:\\kaohe\\.venv\\Scripts\\python.exe" -X utf8 "D:\\kaohe\\src\\train.py"
    & "D:\\kaohe\\.venv\\Scripts\\python.exe" -X utf8 "D:\\kaohe\\src\\train.py" --epochs 120 --imgsz 960
"""
import argparse
import ctypes
import os
import shutil
import sys
import time

if os.name == "nt":
    try:
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
    except Exception:
        pass
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from ultralytics import YOLO

ROOT = r"D:\kaohe"
WEIGHTS = os.path.join(ROOT, "weights")
PRETRAINED = os.path.join(WEIGHTS, "yolov8n.pt")
BEST = os.path.join(WEIGHTS, "best.pt")
DATA_YAML = os.path.join(ROOT, "configs", "data.yaml")
RUNS_DIR = os.path.join(ROOT, "runs", "detect")
LOG_MD = os.path.join(ROOT, "docs", "training_log.md")


def parse_args():
    ap = argparse.ArgumentParser(description="YOLOv8n 装甲板迁移学习微调")
    ap.add_argument("--epochs", type=int, default=100, help="训练轮数，默认 100")
    ap.add_argument("--imgsz", type=int, default=640, help="输入分辨率，默认 640；小目标可试 960")
    ap.add_argument("--batch", type=int, default=16, help="批大小，默认 16")
    ap.add_argument("--patience", type=int, default=20, help="早停轮数，默认 20")
    ap.add_argument("--lr0", type=float, default=0.01, help="初始学习率，默认 0.01")
    ap.add_argument("--workers", type=int, default=2, help="数据加载线程数，Windows 建议 0~2")
    ap.add_argument("--device", default="0", help="设备，默认 0 表示第一块 GPU；CPU 填 cpu")
    ap.add_argument("--name", default="armor_v8n", help="runs/detect 下的实验目录名")
    ap.add_argument("--resume", action="store_true", help="从最近一次中断的训练恢复")
    ap.add_argument("--mosaic", type=float, default=0.5, help="Mosaic 增强概率，默认 0.5")
    return ap.parse_args()


def safe_rel(path):
    """跨盘符时直接返回原路径，避免 os.path.relpath 抛 ValueError。"""
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:
        return str(path)


def normalize_metrics(d):
    """兼容 Ultralytics 不同版本的指标键名。"""
    return {
        "mp": d.get("metrics/precision(B)", d.get("mp", "N/A")),
        "mr": d.get("metrics/recall(B)", d.get("mr", "N/A")),
        "map50": d.get("metrics/mAP50(B)", d.get("map50", "N/A")),
        "map75": d.get("metrics/mAP75(B)", d.get("map75", "N/A")),
        "map": d.get("metrics/mAP50-95(B)", d.get("map", "N/A")),
    }


def write_training_log(args, metrics, elapsed_s, result_dir):
    """把训练参数与验证指标写入 docs/training_log.md，作为训练记录留档。"""
    def fmt(d, keys):
        return "\n".join("- {}: {}".format(k, d.get(k, "N/A")) for k in keys)

    md = """# 模型微调训练记录

> 本记录由 `src/train.py` 自动生成，所有权重均由官方 COCO 预训练权重 `weights/yolov8n.pt`
> 在自建红/蓝装甲板数据集上微调得到，未使用任何他人已训练的装甲板权重。

## 训练配置

- 基础权重：`weights/yolov8n.pt`（Ultralytics 官方 COCO 预训练）
- 数据集配置：`configs/data.yaml`（`0 = red_armor`，`1 = blue_armor`）
- 训练集 / 验证集 / 测试集：970 / 276 / 139 张（共 1385 张、2192 框）
- 设备：{}
- epochs: {} | patience: {} | imgsz: {} | batch: {} | lr0: {} | workers: {}
- mosaic: {} | hsv_h: 0.005（几乎不扰动色相，避免红/蓝颜色标签被增强翻转）
- 优化器：auto | 学习率调度：cosine | 早停：启用
- 训练输出目录：`{}`
- 训练耗时：{:.1f} 秒（约 {:.1f} 分钟）

## val 集验证指标

{}

## 产出文件

- `weights/best.pt`：验证集 mAP 最优权重（从 `{}` 复制）
- `runs/detect/{}/results.svg`（或 `.png`）：loss / mAP / Precision / Recall 曲线
- `runs/detect/{}/confusion_matrix.svg`（或 `.png`）：混淆矩阵
- `runs/detect/{}/BoxPR_curve.svg`（或 `PR_curve.png`）：PR 曲线
- `runs/detect/{}/args.yaml`：完整训练超参

> 微调前后在 test 集上的定量与定性对比见阶段 5（`src/eval_compare.py`）。
""".format(
        args.device, args.epochs, args.patience, args.imgsz, args.batch,
        args.lr0, args.workers, args.mosaic,
        safe_rel(result_dir), elapsed_s, elapsed_s / 60.0,
        fmt(metrics, ["mp", "mr", "map50", "map75", "map"]),
        safe_rel(os.path.join(result_dir, "weights", "best.pt")),
        args.name, args.name, args.name, args.name,
    )
    with open(LOG_MD, "w", encoding="utf-8") as f:
        f.write(md)
    print("训练记录已写入: " + LOG_MD)


def main():
    args = parse_args()
    os.makedirs(RUNS_DIR, exist_ok=True)

    if not os.path.isfile(PRETRAINED):
        print("缺少官方预训练权重: " + PRETRAINED)
        sys.exit(1)
    if not os.path.isfile(DATA_YAML):
        print("缺少数据配置: " + DATA_YAML)
        sys.exit(1)

    print("=== 迁移学习微调 ===")
    print("基础权重: " + PRETRAINED)
    print("数据配置: " + DATA_YAML)
    print("epochs={} imgsz={} batch={} device={} patience={} lr0={}".format(
        args.epochs, args.imgsz, args.batch, args.device, args.patience, args.lr0))

    model = YOLO(PRETRAINED)
    t0 = time.time()
    results = model.train(
        data=DATA_YAML,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        lr0=args.lr0,
        workers=args.workers,
        device=args.device,
        project=os.path.join(ROOT, "runs", "detect"),
        name=args.name,
        exist_ok=True,
        resume=args.resume,
        mosaic=args.mosaic,
        hsv_h=0.005,       # 保护红蓝色相，避免颜色分类标签被增强翻转
        hsv_s=0.5,
        hsv_v=0.4,
        cos_lr=True,
        plots=True,
        verbose=True,
    )
    elapsed = time.time() - t0
    result_dir = os.path.join(RUNS_DIR, args.name)
    src_best = os.path.join(result_dir, "weights", "best.pt")

    if os.path.isfile(src_best):
        shutil.copy2(src_best, BEST)
        print("最优权重已复制到: " + BEST)
    else:
        print("警告: 未找到 best.pt: " + src_best)

    # 显式在 val 集评估最优权重，取得稳定的指标键名
    val_res = model.val(
        data=DATA_YAML, split="val", imgsz=args.imgsz,
        batch=args.batch, device=args.device, verbose=False,
        project=os.path.join(ROOT, "runs", "detect"),
        name=args.name + "_val", exist_ok=True,
    )
    raw_metrics = getattr(val_res, "results_dict", {}) or {}
    metrics = normalize_metrics(raw_metrics)
    print("=== val 指标 ===")
    for k in ("mp", "mr", "map50", "map75", "map"):
        v = metrics[k]
        print("  {}: {}".format(k, "{:.4f}".format(v) if isinstance(v, (int, float)) else v))
    print("训练耗时: {:.1f} 秒 ({:.1f} 分钟)".format(elapsed, elapsed / 60.0))
    write_training_log(args, metrics, elapsed, result_dir)


if __name__ == "__main__":
    main()
