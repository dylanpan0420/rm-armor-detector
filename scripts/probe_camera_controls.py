# -*- coding: utf-8 -*-
"""探测本机 USB 摄像头(index=0)在 DSHOW / MSMF 下可生效的曝光、增益与白平衡控制项。"""
import os
import cv2
import numpy as np

OUT = r"D:\kaohe\results\scenarios"
os.makedirs(OUT, exist_ok=True)

PROPS = [
    ("AUTO_EXPOSURE", cv2.CAP_PROP_AUTO_EXPOSURE, [0.25, 0.75, 0.0, 1.0]),
    ("EXPOSURE", cv2.CAP_PROP_EXPOSURE, [-6, -4, -2, 0, 2, 4]),
    ("BRIGHTNESS", cv2.CAP_PROP_BRIGHTNESS, [0, 32, 64, 100]),
    ("GAIN", cv2.CAP_PROP_GAIN, [0, 50, 100]),
    ("AUTO_WB", cv2.CAP_PROP_AUTO_WB, [0.0, 1.0]),
    ("WB_TEMP", cv2.CAP_PROP_WB_TEMPERATURE, [3000, 6500]),
]

def grab(cap, n=5):
    frame = None
    for _ in range(n):
        ret, f = cap.read()
        if ret:
            frame = f
    return frame

def stats(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(g.mean()), float(np.percentile(g, 95)), tuple(round(float(np.mean(frame[:, :, c])), 1) for c in range(3))

for backend_name, backend in (("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)):
    cap = cv2.VideoCapture(0, backend)
    if not cap.isOpened():
        print("=== %s: OPEN FAILED ===" % backend_name)
        continue
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    base = grab(cap, 8)
    if base is None:
        print("=== %s: READ FAILED ===" % backend_name)
        cap.release()
        continue
    bm, bp, bc = stats(base)
    print("=== %s | default %.1f mean, p95=%.0f, BGR=%s ===" % (backend_name, bm, bp, bc))
    cv2.imwrite(os.path.join(OUT, "probe_%s_default.jpg" % backend_name), base)
    for pname, prop, values in PROPS:
        orig = cap.get(prop)
        results = []
        for v in values:
            ok = cap.set(prop, v)
            f = grab(cap, 5)
            if f is None:
                results.append("%s:READ_FAIL" % v)
                continue
            m, p95, bgr = stats(f)
            results.append("%s->get=%.2f,mean=%.1f,p95=%.0f" % (v, cap.get(prop), m, p95))
            if pname == "EXPOSURE" and v in (-4, 2):
                cv2.imwrite(os.path.join(OUT, "probe_%s_exp_%s.jpg" % (backend_name, v)), f)
        cap.set(prop, orig)
        grab(cap, 3)
        print("  %-14s orig=%.2f | %s" % (pname, orig, " ; ".join(results)))
    cap.release()
