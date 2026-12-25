# -*- coding: utf-8 -*-
"""小目标（远距离装甲板）诊断：按目标像素宽度分档统计召回率与推理耗时。

用于定位「放远了识别不出来」的原因，并对比 imgsz / conf 参数组合的效果。
用法：
    & "D:\\kaohe\\.venv\\Scripts\\python.exe" -u -X utf8 "D:\\kaohe\\scripts\\diagnose_small_targets.py"
"""
import argparse
import ctypes
import os
import sys
import time

import cv2
import numpy as np

if os.name == "nt":
    try:
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
    except Exception:
        pass
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from ultralytics import YOLO

ROOT = r"D:\kaohe"
TEST_IMG = os.path.join(ROOT, "datasets", "armor", "images", "test")
TEST_LBL = os.path.join(ROOT, "datasets", "armor", "labels", "test")
DEFAULT_W = os.path.join(ROOT, "weights", "best.pt")
BINS = [(0, 32), (32, 64), (64, 1e9)]
BIN_NAMES = ["<32px", "32~64px", ">=64px"]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_gt():
    """返回 [(img_path, [(cls, x1, y1, x2, y2, width_px), ...]), ...]。"""
    items = []
    for f in sorted(os.listdir(TEST_IMG)):
        if not f.lower().endswith((".jpg", ".png")):
            continue
        lp = os.path.join(TEST_LBL, os.path.splitext(f)[0] + ".txt")
        if not os.path.isfile(lp):
            continue
        img = cv2.imread(os.path.join(TEST_IMG, f))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = []
        for line in open(lp, encoding="utf-8"):
            p = line.split()
            if len(p) < 5:
                continue
            cls, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
            x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
            x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
            gt.append((cls, x1, y1, x2, y2, bw * w))
        items.append((os.path.join(TEST_IMG, f), gt))
    return items


def evaluate(model, items, imgsz, conf, device):
    hits = [0] * len(BINS)
    totals = [0] * len(BINS)
    tp_confs = []
    t0 = time.perf_counter()
    for path, gt in items:
        res = model(path, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        preds = []
        if res.boxes is not None:
            for box in res.boxes:
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                preds.append((int(box.cls.item()), (x1, y1, x2, y2), float(box.conf.item())))
        for g in gt:
            cls, gx1, gy1, gx2, gy2, wpx = g
            bi = next(i for i, (lo, hi) in enumerate(BINS) if lo <= wpx < hi)
            totals[bi] += 1
            best = 0.0
            best_conf = 0.0
            for pc, pbox, pconf in preds:
                if pc == cls:
                    v = iou((gx1, gy1, gx2, gy2), pbox)
                    if v > best:
                        best, best_conf = v, pconf
            if best >= 0.5:
                hits[bi] += 1
                tp_confs.append(best_conf)
    dt = time.perf_counter() - t0
    fps = len(items) / max(dt, 1e-3)
    return hits, totals, tp_confs, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=DEFAULT_W)
    ap.add_argument("--imgsz", default="640,960,1280")
    ap.add_argument("--conf", default="0.30,0.15")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    model = YOLO(args.weights)
    items = load_gt()
    print("测试集: {} 图 / {} 框".format(len(items), sum(len(g) for _, g in items)))
    for lo, hi in BINS:
        n = sum(1 for _, gt in items for g in gt if lo <= g[5] < hi)
        print("  宽度 {:<8s} 框数 {}".format(
            "<32px" if lo == 0 else ("32~64px" if lo == 32 else ">=64px"), n))
    print()
    header = "{:<8s} {:<7s} | {:<14s} {:<14s} {:<14s} | {:>8s} {:>10s}".format(
        "imgsz", "conf", "<32px", "32~64px", ">=64px", "FPS", "TP conf p10")
    print(header)
    print("-" * len(header))
    for sz in [int(x) for x in args.imgsz.split(",")]:
        for cf in [float(x) for x in args.conf.split(",")]:
            hits, totals, confs, fps = evaluate(model, items, sz, cf, args.device)
            recs = ["{}/{} {:.1%}".format(hits[i], totals[i],
                                          hits[i] / totals[i] if totals[i] else 0.0)
                    for i in range(len(BINS))]
            p10 = float(np.percentile(confs, 10)) if confs else 0.0
            print("{:<8d} {:<7.2f} | {:<14s} {:<14s} {:<14s} | {:>8.1f} {:>10.3f}".format(
                sz, cf, recs[0], recs[1], recs[2], fps, p10), flush=True)


if __name__ == "__main__":
    main()
