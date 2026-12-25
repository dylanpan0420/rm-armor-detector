# -*- coding: utf-8 -*-
"""构建全屏演示图页：从开源数据集中挑选真实装甲板图片，裁切居中并生成轮播 HTML。"""
import json
import os
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = r"D:\kaohe"
OUT = os.path.join(ROOT, "demo")
SLIDES = os.path.join(OUT, "slides")
os.makedirs(SLIDES, exist_ok=True)

PICKS = [
    ("red_01_1405.jpg", "train/1405.jpg", "red", "1"),
    ("red_02_0257.jpg", "train/0257.jpg", "red", "2"),
    ("red_03_0031.jpg", "train/0031.jpg", "red", "1"),
    ("red_04_0432.jpg", "train/0432.jpg", "red", "4"),
    ("blue_01_0862.jpg", "val/0862.jpg", "blue", "2"),
    ("blue_02_0846.jpg", "train/0846.jpg", "blue", "1"),
    ("blue_03_1473.jpg", "train/1473.jpg", "blue", "1"),
    ("blue_04_1096.jpg", "train/1096.jpg", "blue", "1"),
    ("mix_01_1157.jpg", "train/1157.jpg", "red+blue", "3 / 4"),
    ("mix_02_0471.jpg", "train/0471.jpg", "red+blue", "4 / 2"),
]

model = YOLO(os.path.join(ROOT, "weights", "best.pt"))
CANVAS_W, CANVAS_H = 1920, 1080
meta = []
tiles = []

for idx, (out_name, rel, color, digit) in enumerate(PICKS, 1):
    split, fname = rel.split("/")
    src = os.path.join(ROOT, "datasets", "armor", "images", split, fname)
    img = cv2.imread(src)
    if img is None:
        raise RuntimeError("missing " + src)
    h, w = img.shape[:2]
    res = model(img, imgsz=960, conf=0.5, device="cuda", verbose=False)[0]
    boxes = list(res.boxes) if res.boxes is not None else []
    confs = [round(float(b.conf.item()), 3) for b in boxes]
    if boxes:
        xs = []
        ys = []
        for b in boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            xs.extend([x1, x2]); ys.extend([y1, y2])
        ux1, uy1, ux2, uy2 = max(0, min(xs)), max(0, min(ys)), min(w, max(xs)), min(h, max(ys))
        uw, uh = max(1, ux2 - ux1), max(1, uy2 - uy1)
        # 以目标并集为中心，留 45% 余量，扩展成接近 16:9 的视野
        margin = 0.45 * max(uw, uh)
        cx, cy = (ux1 + ux2) / 2, (uy1 + uy2) / 2
        cw = max(uw + 2 * margin, uh * 1.6 + 2 * margin)
        ch = cw * 9 / 16
        if ch < uh + 2 * margin:
            ch = uh + 2 * margin
            cw = ch * 16 / 9
        x1 = int(max(0, min(w - 1, cx - cw / 2)))
        y1 = int(max(0, min(h - 1, cy - ch / 2)))
        x2 = int(min(w, x1 + cw))
        y2 = int(min(h, y1 + ch))
        x1 = max(0, x2 - int(cw))
        y1 = max(0, y2 - int(ch))
        if x2 - x1 < 40 or y2 - y1 < 40:
            x1, y1, x2, y2 = 0, 0, w, h
    else:
        x1, y1, x2, y2 = 0, 0, w, h
    crop = img[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    scale = min(CANVAS_W / cw, CANVAS_H / ch, 1.8)
    rs = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_CUBIC)
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    y0 = (CANVAS_H - rs.shape[0]) // 2
    x0 = (CANVAS_W - rs.shape[1]) // 2
    canvas[y0:y0 + rs.shape[0], x0:x0 + rs.shape[1]] = rs
    dst = os.path.join(SLIDES, out_name)
    cv2.imwrite(dst, canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
    meta.append(dict(index=idx, file="slides/" + out_name, source=rel,
                     color=color, digit=digit, conf=max(confs) if confs else 0))
    t = cv2.resize(canvas, (320, 180), interpolation=cv2.INTER_AREA)
    cv2.putText(t, "%02d %s #%s" % (idx, color, digit), (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    tiles.append(t)
    print("%02d %-22s src=%4dx%-4d conf=%s -> %s" % (idx, out_name, w, h, confs, out_name))

with open(os.path.join(OUT, "slides.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

while len(tiles) % 5:
    tiles.append(np.zeros((180, 320, 3), dtype=np.uint8))
rows = [np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]
cv2.imwrite(os.path.join(OUT, "preview.jpg"), np.vstack(rows))
print("done:", OUT)
