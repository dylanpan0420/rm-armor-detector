# -*- coding: utf-8 -*-
"""
阶段 1：官方 COCO 预训练 YOLOv8n 基础推理 demo

用途：
    1. 验证 PyTorch + Ultralytics + OpenCV + USB 摄像头整条推理链路
    2. 对单张图片 / USB 摄像头实时画面做基础目标检测
    3. 在画面中显示检测框、COCO 类别、置信度与 FPS，终端打印目标中心坐标

运行示例（VS Code 集成终端 PowerShell）：
    # USB 摄像头实时检测（默认 index=1 为 Full HD webcam；按 q 退出，按 s 保存当前帧）
    # 本机 index=0 为笔记本内置摄像头，可用 --source 0 切换
    & "D:\\kaohe\\.venv\\Scripts\\python.exe" -X utf8 "D:\\kaohe\\src\\demo_pretrained.py" --source 1

    # 单张图片检测并显示窗口
    & "D:\\kaohe\\.venv\\Scripts\\python.exe" -X utf8 "D:\\kaohe\\src\\demo_pretrained.py" --source "D:\\kaohe\\results\\scenarios\\test.jpg" --save

    # 只跑 10 帧并保存结果图（便于自动化验证，不弹窗）
    & "D:\\kaohe\\.venv\\Scripts\\python.exe" -X utf8 "D:\\kaohe\\src\\demo_pretrained.py" --source 0 --max-frames 10 --no-show --save
"""

import argparse
import ctypes
import os
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = r"D:\kaohe"
DEFAULT_WEIGHTS = os.path.join(ROOT, "weights", "yolov8n.pt")
SAVE_DIR = os.path.join(ROOT, "results", "scenarios")


def setup_utf8():
    """Windows 控制台切换 UTF-8，避免中文输出乱码。"""
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleInputCP(65001)
        except Exception:
            pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def imread_unicode(path, flag=cv2.IMREAD_COLOR):
    """兼容中文路径的读图。"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, flag) if data.size else None


def imwrite_unicode(path, img):
    """兼容中文路径的存图。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


def draw_hud(img, fps, infer_ms, device, count, mode):
    """在画面左上角叠加运行状态信息（英文避免字体缺字）。"""
    lines = [
        f"Pretrained YOLOv8n (COCO) | {mode}",
        f"FPS: {fps:.1f} | infer: {infer_ms:.1f} ms | device: {device}",
        f"conf: {args.conf:.2f} | detected: {count} | press q to quit, s to save",
    ]
    x, y = 10, 12
    for i, text in enumerate(lines):
        org = (x, y + i * 20)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def print_detections(result, frame_idx=None):
    """终端输出每个检测目标的类别、置信度、检测框与中心坐标。"""
    boxes = result.boxes
    prefix = f"[frame {frame_idx}] " if frame_idx is not None else ""
    if boxes is None or len(boxes) == 0:
        print(f"{prefix}未检测到目标")
        return
    names = result.names
    for box in boxes:
        cls_id = int(box.cls.item())
        conf = float(box.conf.item())
        x1, y1, x2, y2 = [round(v, 1) for v in box.xyxy[0].tolist()]
        cx, cy = round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1)
        print(f"{prefix}{names.get(cls_id, cls_id):<12s} conf={conf:.3f} "
              f"box=[{x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}] center=({cx:.0f},{cy:.0f})")


def infer_and_render(model, frame, device, mode, frame_idx=None, show_conf=None):
    """执行一次推理，返回绘制后的画面与推理耗时（毫秒）。"""
    conf = args.conf if show_conf is None else show_conf
    t0 = time.perf_counter()
    results = model(frame, imgsz=args.imgsz, conf=conf, device=device, verbose=False)
    infer_ms = (time.perf_counter() - t0) * 1000.0
    res = results[0]
    plotted = res.plot()  # 自带检测框、类别名与置信度
    print_detections(res, frame_idx)
    return plotted, infer_ms, len(res.boxes)


def run_camera(model, device, cam_id):
    """USB 摄像头实时推理。"""
    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头 index={cam_id}，请检查设备占用或索引")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"摄像头已打开：index={cam_id}, {w}x{h}, device={device}")

    ema_fps = None
    frame_idx = 0
    saved = 0
    total_ms = 0.0
    wall_start = time.perf_counter()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("读取帧失败，退出")
                break
            plotted, infer_ms, count = infer_and_render(model, frame, device, "camera", frame_idx)
            total_ms += infer_ms
            fps = 1000.0 / max(infer_ms, 1e-3)
            ema_fps = fps if ema_fps is None else 0.8 * ema_fps + 0.2 * fps
            draw_hud(plotted, ema_fps, infer_ms, device, count, "camera")

            if args.save and (args.max_frames > 0 or frame_idx == 0):
                out = os.path.join(SAVE_DIR, f"pretrained_cam_{frame_idx:03d}.jpg")
                imwrite_unicode(out, plotted)

            if not args.no_show:
                cv2.imshow("YOLOv8n Pretrained (COCO)", plotted)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    out = os.path.join(SAVE_DIR, f"pretrained_cam_{int(time.time())}.jpg")
                    imwrite_unicode(out, plotted)
                    saved += 1
                    print(f"已保存当前帧：{out}")

            frame_idx += 1
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    wall_s = time.perf_counter() - wall_start
    avg_ms = total_ms / max(frame_idx, 1)
    print(f"摄像头检测结束：共处理 {frame_idx} 帧，手动保存 {saved} 张")
    print(f"性能：平均推理 {avg_ms:.1f} ms（约 {1000.0 / max(avg_ms, 1e-3):.1f} FPS），"
          f"端到端 {frame_idx / max(wall_s, 1e-3):.1f} FPS")


def run_image(model, device, path):
    """单张图片推理。"""
    img = imread_unicode(path)
    if img is None:
        raise FileNotFoundError(f"无法读取图片：{path}")
    plotted, infer_ms, count = infer_and_render(model, img, device, "image")
    draw_hud(plotted, 1000.0 / max(infer_ms, 1e-3), infer_ms, device, count, "image")
    print(f"单图推理耗时：{infer_ms:.1f} ms（约 {1000.0 / max(infer_ms, 1e-3):.1f} FPS）")
    if args.save:
        out = os.path.join(SAVE_DIR, "pretrained_image_result.jpg")
        imwrite_unicode(out, plotted)
        print(f"结果已保存：{out}")
    if not args.no_show:
        cv2.imshow("YOLOv8n Pretrained (COCO)", plotted)
        print("按任意键关闭窗口")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main():
    global args
    parser = argparse.ArgumentParser(description="官方 COCO 预训练 YOLOv8n 基础推理 demo")
    parser.add_argument("--source", default="1", help="摄像头索引(本机 1=Full HD USB, 0=内置)或图片路径，默认 1")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, help="模型权重路径")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--imgsz", type=int, default=640, help="推理输入尺寸")
    parser.add_argument("--save", action="store_true", help="保存检测结果图到 results/scenarios")
    parser.add_argument("--no-show", action="store_true", help="不弹出 OpenCV 窗口（自动化验证用）")
    parser.add_argument("--max-frames", type=int, default=0, help="摄像头模式最多处理帧数，0 表示不限")
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    args = parser.parse_args()
    setup_utf8()

    device = "cpu" if args.cpu else ("cuda" if __import__("torch").cuda.is_available() else "cpu")
    if not os.path.isfile(args.weights):
        raise FileNotFoundError(f"权重不存在：{args.weights}，请先下载官方 yolov8n.pt")
    model = YOLO(args.weights)
    print(f"已加载官方 COCO 预训练权重：{args.weights}")
    print(f"推理设备：{device} | conf={args.conf} | imgsz={args.imgsz}")

    if args.source.isdigit():
        run_camera(model, device, int(args.source))
    else:
        run_image(model, device, args.source)


if __name__ == "__main__":
    main()
