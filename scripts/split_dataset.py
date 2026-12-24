# -*- coding: utf-8 -*-
"""将 ENTERPRIZE 开源装甲板图片与预标注映射为本项目 YOLO 格式并划分 train/val/test。

源标签: 0=死亡状态装甲板, 1=红色灯条/装甲板, 2=蓝色灯条/装甲板
本项目: 0=red_armor, 1=blue_armor（剔除死亡状态框）

用法:
    python -X utf8 scripts/split_dataset.py
    python -X utf8 scripts/split_dataset.py --keep-negative   # 保留仅含死亡状态的图片作负样本
"""
import argparse
import os
import random
import shutil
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
SRC = os.path.join(ROOT, "datasets", "armor", "raw", "enterprize", "RM2025-Armor-Public-Dataset")
IMG_ROOT = os.path.join(ROOT, "datasets", "armor", "images")
LBL_ROOT = os.path.join(ROOT, "datasets", "armor", "labels")
SPLITS = ("train", "val", "test")

# 源类别 -> 本项目类别；0（死亡状态）不映射
CLASS_MAP = {"1": 0, "2": 1}


def convert_label(src_txt):
    """返回 (新行列表, 统计字典)"""
    out = []
    stat = {"0": 0, "1": 0, "2": 0, "invalid": 0}
    if not os.path.exists(src_txt):
        return out, stat
    with open(src_txt, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                if parts:
                    stat["invalid"] += 1
                continue
            cls = parts[0]
            if cls not in CLASS_MAP:
                if cls in stat:
                    stat[cls] += 1
                continue
            try:
                vals = [float(x) for x in parts[1:5]]
            except ValueError:
                stat["invalid"] += 1
                continue
            if not all(0.0 <= v <= 1.0 for v in vals) or vals[2] <= 0 or vals[3] <= 0:
                stat["invalid"] += 1
                continue
            stat[cls] += 1
            out.append("{} {:.6f} {:.6f} {:.6f} {:.6f}\n".format(CLASS_MAP[cls], *vals))
    return out, stat


def clean_split_dirs():
    for split in SPLITS:
        for base in (IMG_ROOT, LBL_ROOT):
            d = os.path.join(base, split)
            os.makedirs(d, exist_ok=True)
            for fn in os.listdir(d):
                if fn == ".gitkeep":
                    continue
                p = os.path.join(d, fn)
                if os.path.isfile(p):
                    os.remove(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train", type=float, default=0.7)
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--keep-negative", action="store_true", help="保留仅含死亡状态/无标注的图片作空标签负样本")
    args = ap.parse_args()

    if not os.path.isdir(SRC):
        print("源目录不存在: " + SRC)
        sys.exit(1)

    imgs = sorted([f for f in os.listdir(SRC) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    records = []
    total_stat = {"0": 0, "1": 0, "2": 0, "invalid": 0}
    neg_count = 0
    for fn in imgs:
        stem = os.path.splitext(fn)[0]
        lines, stat = convert_label(os.path.join(SRC, stem + ".txt"))
        for k in total_stat:
            total_stat[k] += stat[k]
        if not lines:
            neg_count += 1
            if not args.keep_negative:
                continue
        records.append((fn, lines))

    rng = random.Random(args.seed)
    rng.shuffle(records)
    n = len(records)
    n_train = int(n * args.train)
    n_val = int(n * args.val)
    split_of = {}
    for i, (fn, _) in enumerate(records):
        split_of[fn] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")

    clean_split_dirs()
    counts = {s: 0 for s in SPLITS}
    for fn, lines in records:
        split = split_of[fn]
        stem = os.path.splitext(fn)[0]
        shutil.copy2(os.path.join(SRC, fn), os.path.join(IMG_ROOT, split, fn))
        with open(os.path.join(LBL_ROOT, split, stem + ".txt"), "w", encoding="utf-8") as f:
            f.writelines(lines)
        counts[split] += 1

    print("=== 数据集划分完成 ===")
    print("源图片总数: {} | 仅死亡状态/无标注: {} ({})".format(
        len(imgs), neg_count, "已保留为负样本" if args.keep_negative else "已剔除"))
    print("有效图片总数: {}".format(n))
    for s in SPLITS:
        print("  {:<5}: {:>4} 张".format(s, counts[s]))
    print("源标签统计: 死亡状态={}, 红色={}, 蓝色={}, 异常行={}".format(
        total_stat["0"], total_stat["1"], total_stat["2"], total_stat["invalid"]))
    print("映射后类别: 0=red_armor (来自源1), 1=blue_armor (来自源2)")
    print("提示: 请用 LabelImg 打开 images/{train,val,test} 并加载对应 labels 目录逐张核对修正。")


if __name__ == "__main__":
    main()
