# -*- coding: utf-8 -*-
"""为全屏演示页筛选清晰、正对镜头、置信度高的红/蓝装甲板真实图片。"""
import os
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = r"D:\kaohe"
IMG_ROOT = os.path.join(ROOT, "datasets", "armor", "images")
MANUAL = os.path.join(ROOT, "datasets", "armor", "raw", "enterprize", "manual")
OUT_DIR = os.path.join(ROOT, "results", "compare")
os.makedirs(OUT_DIR, exist_ok=True)

model = YOLO(os.path.join(ROOT, "weights", "best.pt"))

items = []
for split in ("train", "val"):
    d = os.path.join(IMG_ROOT, split)
    for f in sorted(os.listdir(d)):
        if f.lower().endswith((".jpg", ".png", ".jpeg")):
            items.append((os.path.join(d, f), split + "/" + f))
if os.path.isdir(MANUAL):
    for f in sorted(os.listdir(MANUAL)):
        if f.lower().endswith((".jpg", ".png", ".jpeg")):
            items.append((os.path.join(MANUAL, f), "manual/" + f))

scored = []
for path, tag in items:
    img = cv2.imread(path)
    if img is None:
        continue
    h, w = img.shape[:2]
    if w < 480 or h < 270:
        continue
    res = model(img, imgsz=960, conf=0.5, device="cuda", verbose=False)[0]
    boxes = res.boxes
    if boxes is None or len(boxes) == 0:
        continue
    cls_list = [int(b.cls.item()) for b in boxes]
    confs = [float(b.conf.item()) for b in boxes]
    widths = []
    for b in boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        widths.append((x2 - x1) / w)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
    best_conf = max(confs)
    max_ratio = max(widths)
    has_red = 0 in cls_list
    has_blue = 1 in cls_list
    # 偏好：分辨率够高、主目标够大、置信度高、框数不过多、画面清晰
    score = best_conf * 2.0 + min(max_ratio, 0.8) * 2.0 + min(sharp / 500.0, 1.0) - 0.08 * max(0, len(boxes) - 2)
    scored.append(dict(path=path, tag=tag, w=w, h=h, n=len(boxes),
                       red=has_red, blue=has_blue, conf=best_conf,
                       ratio=max_ratio, sharp=sharp, score=score))

print("qualified:", len(scored))
def dump(label, rows, n=12):
    print("===", label, "===")
    for i, r in enumerate(rows[:n]):
        print("%2d %-28s %4dx%-4d n=%d R=%d B=%d conf=%.3f w=%.2f sharp=%.0f score=%.2f" % (
            i, r["tag"], r["w"], r["h"], r["n"], r["red"], r["blue"],
            r["conf"], r["ratio"], r["sharp"], r["score"]))

red_only = sorted([r for r in scored if r["red"] and not r["blue"]], key=lambda x: -x["score"])
blue_only = sorted([r for r in scored if r["blue"] and not r["red"]], key=lambda x: -x["score"])
both = sorted([r for r in scored if r["red"] and r["blue"]], key=lambda x: -x["score"])
dump("RED", red_only)
dump("BLUE", blue_only)
dump("BOTH", both)

# 制作候选拼图：每类取前 8，统一缩放 320x180，带序号与类别标注
picks = []
for label, rows in (("R", red_only[:8]), ("B", blue_only[:8]), ("RB", both[:8])):
    for r in rows:
        r["label"] = label
        picks.append(r)
tiles = []
for i, r in enumerate(picks):
    img = cv2.imread(r["path"])
    tile = np.zeros((204, 320, 3), dtype=np.uint8)
    h, w = img.shape[:2]
    sc = min(320.0 / w, 180.0 / h)
    rs = cv2.resize(img, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
    y0 = (180 - rs.shape[0]) // 2
    x0 = (320 - rs.shape[1]) // 2
    tile[y0:y0 + rs.shape[0], x0:x0 + rs.shape[1]] = rs
    cv2.putText(tile, "%02d %s %s c%.2f" % (i, r["label"], r["tag"][-14:], r["conf"]),
                (5, 197), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    tiles.append(tile)
while len(tiles) % 4:
    tiles.append(np.zeros((204, 320, 3), dtype=np.uint8))
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
out = os.path.join(OUT_DIR, "demo_candidates.jpg")
cv2.imwrite(out, np.vstack(rows))
print("sheet:", out, "count:", len(picks))
