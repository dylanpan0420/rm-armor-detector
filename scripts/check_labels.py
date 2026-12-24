# -*- coding: utf-8 -*-
"""校验 YOLO 格式数据集：图片与标签一一对应、格式合法、类别与坐标范围正确。"""
import argparse
import collections
import os
import sys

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
SPLITS = ("train", "val", "test")
VALID_CLASSES = {0, 1}
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="把空标签图片也视为错误")
    args = ap.parse_args()

    errors = []
    warnings = []
    grand = collections.Counter()
    grand_img = 0

    for split in SPLITS:
        idir = os.path.join(IMG_ROOT, split)
        ldir = os.path.join(LBL_ROOT, split)
        if not os.path.isdir(idir) or not os.path.isdir(ldir):
            errors.append("缺少目录: " + idir + " 或 " + ldir)
            continue
        imgs = {os.path.splitext(f)[0]: f for f in os.listdir(idir)
                if f.lower().endswith(IMAGE_EXTS)}
        lbls = {os.path.splitext(f)[0]: f for f in os.listdir(ldir)
                if f.lower().endswith(".txt")}
        for stem in sorted(set(imgs) ^ set(lbls)):
            if stem in imgs:
                (errors if args.strict else warnings).append(
                    "[{}] 缺少标签: {}".format(split, lbls.get(stem, imgs[stem])))
            else:
                errors.append("[{}] 标签无对应图片: {}".format(split, lbls[stem]))

        cls_cnt = collections.Counter()
        box_cnt = 0
        empty_cnt = 0
        for stem in sorted(set(imgs) & set(lbls)):
            p = os.path.join(ldir, lbls[stem])
            lines = open(p, "r", encoding="utf-8-sig", errors="replace").read().splitlines()
            valid_lines = 0
            for ln, line in enumerate(lines, 1):
                s = line.strip()
                if not s:
                    continue
                parts = s.split()
                if len(parts) != 5:
                    errors.append("[{}] {} 第{}行 列数不为5: {}".format(split, lbls[stem], ln, s))
                    continue
                try:
                    c = int(parts[0])
                    x, y, w, h = [float(v) for v in parts[1:]]
                except ValueError:
                    errors.append("[{}] {} 第{}行 数值非法: {}".format(split, lbls[stem], ln, s))
                    continue
                if c not in VALID_CLASSES:
                    errors.append("[{}] {} 第{}行 类别非法: {}".format(split, lbls[stem], ln, c))
                    continue
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
                        and x - w / 2 >= -1e-6 and x + w / 2 <= 1 + 1e-6
                        and y - h / 2 >= -1e-6 and y + h / 2 <= 1 + 1e-6):
                    errors.append("[{}] {} 第{}行 坐标越界: {}".format(split, lbls[stem], ln, s))
                    continue
                cls_cnt[c] += 1
                box_cnt += 1
                valid_lines += 1
            if valid_lines == 0:
                empty_cnt += 1
        grand_img += len(imgs)
        grand.update(cls_cnt)
        print("[{}] 图片 {:>4} 张 | 标签框 {:>5} 个 | red_armor {:>4} | blue_armor {:>4} | 空标签 {}".format(
            split, len(imgs), box_cnt, cls_cnt[0], cls_cnt[1], empty_cnt))

    print("\n合计: {} 张图片, {} 个标注框 (red_armor={}, blue_armor={})".format(
        grand_img, sum(grand.values()), grand[0], grand[1]))
    for w in warnings[:10]:
        print("[WARN] " + w)
    if len(warnings) > 10:
        print("[WARN] ... 另有 {} 条".format(len(warnings) - 10))
    for e in errors[:20]:
        print("[ERROR] " + e)
    if len(errors) > 20:
        print("[ERROR] ... 另有 {} 条".format(len(errors) - 20))
    print("校验结果: " + ("通过" if not errors else "失败，共 {} 处错误".format(len(errors))))
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
