# -*- coding: utf-8 -*-
"""微调前后效果对比：官方 COCO yolov8n.pt vs 自训 weights/best.pt。

在同一 test 集上做定量评估（P / R / mAP50 / mAP50-95 / FPS），并挑选典型图片
生成并排检测效果对比图，输出指标表到 results/compare/。

用法：
    & "D:\\kaohe\\.venv\\Scripts\\python.exe" -X utf8 "D:\\kaohe\\src\\eval_compare.py"
"""
import argparse
import ctypes
import csv
import os
import sys
import time

if os.name == "nt":
    try:
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
    except Exception:
        pass
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = r"D:\kaohe"
DATA_YAML = os.path.join(ROOT, "configs", "data.yaml")
BASE_W = os.path.join(ROOT, "weights", "yolov8n.pt")
BEST_W = os.path.join(ROOT, "weights", "best.pt")
TEST_IMG = os.path.join(ROOT, "datasets", "armor", "images", "test")
TEST_LBL = os.path.join(ROOT, "datasets", "armor", "labels", "test")
OUT_DIR = os.path.join(ROOT, "results", "compare")
NAMES = {0: "red_armor", 1: "blue_armor"}
COLORS = {0: (0, 0, 255), 1: (255, 0, 0)}


def norm(d):
    return {
        "P": d.get("metrics/precision(B)", 0.0),
        "R": d.get("metrics/recall(B)", 0.0),
        "mAP50": d.get("metrics/mAP50(B)", 0.0),
        "mAP50-95": d.get("metrics/mAP50-95(B)", 0.0),
    }


def eval_one(weight_path, imgsz, device, tag):
    from ultralytics import YOLO as _Y
    model = _Y(weight_path)
    t0 = time.time()
    res = model.val(data=DATA_YAML, split="test", imgsz=imgsz,
                    batch=16, device=device, verbose=False,
                    project=os.path.join(ROOT, "runs", "detect"),
                    name="compare_" + tag, exist_ok=True)
    dt = time.time() - t0
    m = norm(getattr(res, "results_dict", {}) or {})
    speed = getattr(res, "speed", {}) or {}
    ms = sum(float(speed.get(k, 0.0)) for k in ("preprocess", "inference", "postprocess"))
    m["fps"] = 1000.0 / ms if ms > 0 else 0.0
    m["val_seconds"] = dt
    print("[{}] P={:.4f} R={:.4f} mAP50={:.4f} mAP50-95={:.4f} FPS={:.1f}".format(
        tag, m["P"], m["R"], m["mAP50"], m["mAP50-95"], m["fps"]))
    return model, m


def draw_boxes(img, boxes, title, is_gt=False):
    vis = img.copy()
    h, w = vis.shape[:2]
    for box in boxes:
        if is_gt:
            cls = int(box[0]); x, y, bw, bh = map(float, box[1:5])
            x1, y1 = int((x - bw / 2) * w), int((y - bh / 2) * h)
            x2, y2 = int((x + bw / 2) * w), int((y + bh / 2) * h)
            label = "GT:" + NAMES.get(cls, str(cls))
            col = COLORS.get(cls, (0, 255, 0))
        else:
            xyxy = box.xyxy[0].tolist()
            x1, y1, x2, y2 = map(int, xyxy)
            cls = int(box.cls[0]); conf = float(box.conf[0])
            label = "{} {:.2f}".format(NAMES.get(cls, str(cls)), conf)
            col = COLORS.get(cls, (0, 255, 0))
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        cv2.putText(vis, label, (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, col, 2)
    cv2.putText(vis, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    return cv2.resize(vis, (640, int(h * 640 / w)))


def build_figure(base_model, best_model, num=4, imgsz=640, device="0"):
    files = sorted(f for f in os.listdir(TEST_IMG) if f.lower().endswith((".jpg", ".png")))
    # 优先选同时含红、蓝两类的图片，便于展示颜色分类能力
    picked = []
    for f in files:
        lp = os.path.join(TEST_LBL, os.path.splitext(f)[0] + ".txt")
        if not os.path.isfile(lp):
            continue
        cls = {int(l.split()[0]) for l in open(lp, encoding="utf-8") if l.strip()}
        if len(cls) >= 2:
            picked.append(f)
    picked += [f for f in files if f not in picked]
    picked = picked[:num]

    rows = []
    for f in picked:
        img = cv2.imread(os.path.join(TEST_IMG, f))
        if img is None:
            continue
        lp = os.path.join(TEST_LBL, os.path.splitext(f)[0] + ".txt")
        gt = [l.split() for l in open(lp, encoding="utf-8").read().splitlines() if l.strip()] if os.path.isfile(lp) else []
        r0 = base_model(img, imgsz=imgsz, conf=0.25, device=device, verbose=False)[0]
        r1 = best_model(img, imgsz=imgsz, conf=0.25, device=device, verbose=False)[0]
        left = draw_boxes(img, r0.boxes, "Before (COCO yolov8n)")
        right = draw_boxes(img, r1.boxes, "After (self-trained best.pt)")
        rows.append((f, np.hstack([left, right])))
    if not rows:
        print("警告: 未能生成对比图")
        return []
    out = os.path.join(OUT_DIR, "before_after.jpg")
    # 每行前加文件名条
    blocks = []
    for f, pair in rows:
        bar = np.full((26, pair.shape[1], 3), 30, dtype=np.uint8)
        cv2.putText(bar, f, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        blocks.append(np.vstack([bar, pair]))
    cv2.imwrite(out, np.vstack(blocks))
    print("对比图已保存: " + out)
    return [f for f, _ in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--num", type=int, default=4, help="并排对比图选取的图片数")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    if not os.path.isfile(BEST_W):
        print("缺少自训权重: " + BEST_W)
        sys.exit(1)

    base_model, m_base = eval_one(BASE_W, args.imgsz, args.device, "微调前")
    best_model, m_best = eval_one(BEST_W, args.imgsz, args.device, "微调后")

    csv_path = os.path.join(OUT_DIR, "metrics_compare.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["模型", "Precision", "Recall", "mAP50", "mAP50-95", "FPS"])
        w.writerow(["微调前 (COCO yolov8n.pt)", m_base["P"], m_base["R"], m_base["mAP50"], m_base["mAP50-95"], m_base["fps"]])
        w.writerow(["微调后 (自训 best.pt)", m_best["P"], m_best["R"], m_best["mAP50"], m_best["mAP50-95"], m_best["fps"]])
    print("指标表已保存: " + csv_path)

    picked = build_figure(base_model, best_model, args.num, args.imgsz, args.device)
    print("对比样本: " + ", ".join(picked))


if __name__ == "__main__":
    main()
