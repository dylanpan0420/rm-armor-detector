# -*- coding: utf-8 -*-
"""把 YOLO 标签框画回图片，用于人工抽查预标注是否正确。

输出目录: results/compare/label_preview/（不纳入版本管理）
用法:
    python -X utf8 scripts/visualize_labels.py --split train --num 12
"""
import argparse
import os
import random
import sys

import cv2

if os.name == "nt":
    try:
        import ctypes
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
    except Exception:
        pass
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\kaohe"
IMG_ROOT = os.path.join(ROOT, "datasets", "armor", "images")
LBL_ROOT = os.path.join(ROOT, "datasets", "armor", "labels")
OUT = os.path.join(ROOT, "results", "compare", "label_preview")
NAMES = {0: ("red_armor", (0, 0, 255)), 1: ("blue_armor", (255, 0, 0))}


def imread_unicode(p):
    import numpy as np
    data = np.fromfile(p, dtype="uint8")
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=("train", "val", "test"))
    ap.add_argument("--num", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    idir = os.path.join(IMG_ROOT, args.split)
    ldir = os.path.join(LBL_ROOT, args.split)
    os.makedirs(OUT, exist_ok=True)
    stems = sorted({os.path.splitext(f)[0] for f in os.listdir(idir)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))})
    if args.seed >= 0:
        random.Random(args.seed).shuffle(stems)
    chosen = stems[:args.num]

    saved = 0
    for stem in chosen:
        img_path = next((os.path.join(idir, stem + e) for e in (".jpg", ".png", ".jpeg")
                         if os.path.exists(os.path.join(idir, stem + e))), None)
        if not img_path:
            continue
        img = imread_unicode(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        txt = os.path.join(ldir, stem + ".txt")
        if os.path.exists(txt):
            for line in open(txt, "r", encoding="utf-8-sig", errors="ignore"):
                p = line.strip().split()
                if len(p) != 5:
                    continue
                try:
                    c = int(p[0])
                    x, y, bw, bh = [float(v) for v in p[1:]]
                except ValueError:
                    continue
                if c not in NAMES:
                    continue
                name, color = NAMES[c]
                x1, y1 = int((x - bw / 2) * w), int((y - bh / 2) * h)
                x2, y2 = int((x + bw / 2) * w), int((y + bh / 2) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img, name, (max(0, x1), max(18, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(img, "{} / {}".format(args.split, stem), (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(OUT, "{}_{}.jpg".format(args.split, stem)), img)
        saved += 1
    print("已输出 {} 张标注预览图到: {}".format(saved, OUT))
    print("红框=red_armor, 蓝框=blue_armor")


if __name__ == "__main__":
    main()
