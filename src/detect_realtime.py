# -*- coding: utf-8 -*-
"""阶段 6：基于自训权重的 RoboMaster 装甲板实时检测系统。

功能：
    - USB 摄像头实时检测红/蓝装甲板（默认 index=0，本机广角 USB 相机；实测确认）
    - 显示检测框、类别、置信度、中心十字与 (cx, cy) 坐标、FPS 与推理耗时
    - 现场按键切换锁定目标颜色：R 锁红、B 锁蓝、A/Tab 循环、Q 退出、S 保存当前帧
    - 可选 --calib 加载棋盘标定参数，逐帧去畸变后再检测与输出坐标
    - 默认锁定手动曝光与白平衡（DSHOW 实测 EXPOSURE 可控），避免目标放远时 AE 抬亮画面
    - 可选 --roi 将推理限定在屏幕/演示区域，排除桌面耳机、键盘灯等外围误检

运行示例（VS Code 集成终端 PowerShell）：
    & "D:\\kaohe\\.venv\\Scripts\\python.exe" -X utf8 "D:\\kaohe\\src\\detect_realtime.py"
    & "D:\\kaohe\\.venv\\Scripts\\python.exe" -X utf8 "D:\\kaohe\\src\\detect_realtime.py" --lock red
    & "D:\\kaohe\\.venv\\Scripts\\python.exe" -X utf8 "D:\\kaohe\\src\\detect_realtime.py" --calib "D:\\kaohe\\configs\\camera_calibration.yaml"
    & "D:\\kaohe\\.venv\\Scripts\\python.exe" -X utf8 "D:\\kaohe\\src\\detect_realtime.py" --source "D:\\kaohe\\datasets\\armor\\images\\test\\0950.jpg" --save --no-show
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
DEFAULT_WEIGHTS = os.path.join(ROOT, "weights", "best.pt")
SAVE_DIR = os.path.join(ROOT, "results", "scenarios")
NAMES = {0: "red_armor", 1: "blue_armor"}
# OpenCV 使用 BGR：红色 (0,0,255)，蓝色 (255,0,0)
COLORS = {0: (0, 0, 255), 1: (255, 0, 0)}
LOCK_CYCLE = ["all", "red", "blue"]
BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}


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
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, flag) if data.size else None


def imwrite_unicode(path, img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


def configure_camera(cap):
    """锁定成像参数，抑制自动曝光随距离/取景内容变化导致的亮度漂移。

    本机 USB 相机(index=0) DSHOW 实测：AUTO_EXPOSURE=0.75 为手动、0.25 为自动；
    EXPOSURE 有效范围约 -6~0（-4 为默认正常亮度，-2 以上明显偏亮）。
    """
    sets = [(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25 if args.auto_exposure else 0.75)]
    if not args.auto_exposure:
        sets.append((cv2.CAP_PROP_EXPOSURE, args.exposure))
    if not args.auto_wb:
        sets.append((cv2.CAP_PROP_AUTO_WB, 0.0))
        sets.append((cv2.CAP_PROP_WB_TEMPERATURE, args.wb_temp))
    if args.gain is not None:
        sets.append((cv2.CAP_PROP_GAIN, args.gain))
    if args.brightness is not None:
        sets.append((cv2.CAP_PROP_BRIGHTNESS, args.brightness))
    for prop, val in sets:
        cap.set(prop, val)
    # 等待 ISP 曝光/白平衡收敛，再读取实际生效值
    for _ in range(6):
        ret, _ = cap.read()
        if not ret:
            break
    print("相机成像参数: backend={} | auto_exp={} | exp={} | auto_wb={} | wb_temp={}".format(
        args.backend, args.auto_exposure,
        round(cap.get(cv2.CAP_PROP_EXPOSURE), 2), args.auto_wb, args.wb_temp))
    if args.gain is not None:
        print("  gain={:.1f}".format(cap.get(cv2.CAP_PROP_GAIN)))
    if args.brightness is not None:
        print("  brightness={:.1f}".format(cap.get(cv2.CAP_PROP_BRIGHTNESS)))


def parse_roi(text, width, height):
    """解析 --roi：归一化 0~1 坐标或像素坐标，返回 (x1,y1,x2,y2)。"""
    if not text:
        return None
    vals = [float(v) for v in text.replace(" ", "").split(",")]
    if len(vals) != 4:
        raise ValueError("--roi 需要 4 个逗号分隔数字：x1,y1,x2,y2")
    if max(vals) <= 1.5:
        x1, y1, x2, y2 = vals[0] * width, vals[1] * height, vals[2] * width, vals[3] * height
    else:
        x1, y1, x2, y2 = vals
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(width, int(x2)), min(height, int(y2))
    if x2 - x1 < 32 or y2 - y1 < 32:
        raise ValueError("ROI 区域过小: {}".format((x1, y1, x2, y2)))
    return x1, y1, x2, y2


def shift_boxes(detections, dx, dy):
    """把 ROI 内推理得到的框平移回整帧坐标系。"""
    return [(c, conf, x1 + dx, y1 + dy, x2 + dx, y2 + dy, cx + dx, cy + dy)
            for c, conf, x1, y1, x2, y2, cx, cy in detections]


def load_undistort_maps(calib_path, width, height):
    """读取 OpenCV FileStorage 标定文件，返回预计算的 remap 查找表。

    标定 yaml 需包含 camera_matrix (3x3) 与 dist_coeffs (1xN 或 Nx1)。
    """
    if not calib_path:
        return None
    fs = cv2.FileStorage(calib_path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise FileNotFoundError("无法读取标定文件: " + calib_path)
    k = fs.getNode("camera_matrix").mat()
    d = fs.getNode("dist_coeffs").mat()
    fs.release()
    if k is None or d is None:
        raise ValueError("标定文件缺少 camera_matrix 或 dist_coeffs: " + calib_path)
    d = d.reshape(-1, 1).astype(np.float64)
    new_k, _ = cv2.getOptimalNewCameraMatrix(k, d, (width, height), 1, (width, height))
    map1, map2 = cv2.initUndistortRectifyMap(
        k, d, None, new_k, (width, height), cv2.CV_16SC2)
    print("已加载相机标定，逐帧去畸变: " + calib_path)
    return map1, map2


def apply_undistort(frame, maps):
    return cv2.remap(frame, maps[0], maps[1], cv2.INTER_LINEAR) if maps else frame


def filter_boxes(result, lock, conf_floor=None):
    """按锁定颜色过滤检测结果，返回 (cls_id, conf, x1, y1, x2, y2, cx, cy)。"""
    out = []
    if result.boxes is None:
        return out
    floor = args.conf if conf_floor is None else conf_floor
    for box in result.boxes:
        cls = int(box.cls.item())
        if cls not in NAMES:
            continue
        if lock != "all" and NAMES[cls] != lock + "_armor":
            continue
        conf = float(box.conf.item())
        if conf < floor:
            continue
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        out.append((cls, conf, x1, y1, x2, y2, (x1 + x2) / 2, (y1 + y2) / 2))
    return out


def calc_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = max(0.0, (ax2 - ax1) * (ay2 - ay1)) + max(0.0, (bx2 - bx1) * (by2 - by1)) - inter
    return inter / union if union > 1e-6 else 0.0


class TemporalStabilizer:
    """多帧轨迹确认 + 迟滞续命 + 坐标平滑，抑制单帧误检与远距忽有忽无。"""

    def __init__(self, window=6, min_hits=2, iou_thr=0.15, hold_ratio=0.55, smooth=0.45):
        self.window = window
        self.min_hits = min_hits
        self.iou_thr = iou_thr
        self.hold_ratio = hold_ratio
        self.smooth = smooth
        self.tracks = []
        self.frame = 0

    def reset(self):
        self.tracks = []
        self.frame = 0

    def update(self, candidates):
        """candidates: filter_boxes 输出(已放宽到 conf*hold_ratio)，返回稳定后的检测列表。"""
        self.frame += 1
        matched = set()
        for det in candidates:
            cls, conf, x1, y1, x2, y2, _, _ = det
            box = (x1, y1, x2, y2)
            best_idx, best_iou = -1, 0.0
            for i, t in enumerate(self.tracks):
                if i in matched or t["cls"] != cls or self.frame - t["last"] > 2:
                    continue
                iou = calc_iou(t["box"], box)
                if iou > best_iou:
                    best_iou, best_idx = iou, i
            if best_idx >= 0 and best_iou >= self.iou_thr:
                t = self.tracks[best_idx]
                matched.add(best_idx)
                # 已确认轨迹可用低置信度候选续命，未确认轨迹仍需达到正式阈值
                if t["hits"] < self.min_hits and conf < args.conf:
                    continue
                k = self.smooth if t["hits"] >= self.min_hits else 0.25
                t["box"] = tuple((1 - k) * t["box"][j] + k * box[j] for j in range(4))
                t["conf"] = (1 - k) * t["conf"] + k * conf
                t["hits"] += 1
                t["last"] = self.frame
            elif conf >= args.conf:
                self.tracks.append(dict(cls=cls, box=box, conf=conf,
                                        hits=1, last=self.frame))
        # 清理过期轨迹
        self.tracks = [t for t in self.tracks if self.frame - t["last"] <= 2]
        out = []
        for t in self.tracks:
            if t["hits"] >= self.min_hits and self.frame - t["last"] <= 1:
                x1, y1, x2, y2 = t["box"]
                out.append((t["cls"], t["conf"], x1, y1, x2, y2,
                            (x1 + x2) / 2, (y1 + y2) / 2))
        return out


def draw_detections(frame, detections):
    """绘制检测框、类别/置信度标签、中心十字与像素中心坐标。"""
    for cls, conf, x1, y1, x2, y2, cx, cy in detections:
        col = COLORS.get(cls, (0, 255, 0))
        ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
        icx, icy = int(round(cx)), int(round(cy))
        cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), col, 2)
        # 中心十字
        cv2.drawMarker(frame, (icx, icy), col, cv2.MARKER_CROSS, 14, 2)
        label = "{} {:.2f}".format(NAMES[cls], conf)
        ly = max(20, iy1 - 6)
        cv2.putText(frame, label, (ix1, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, label, (ix1, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, col, 1, cv2.LINE_AA)
        coord = "({},{})".format(icx, icy)
        cy_txt = min(frame.shape[0] - 6, iy2 + 18)
        cv2.putText(frame, coord, (ix1, cy_txt), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, coord, (ix1, cy_txt), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def draw_hud(frame, fps, infer_ms, lock, count, calib_on, luma=None, stab_on=True):
    """顶部状态栏。"""
    hud = np.zeros((78, frame.shape[1], 3), dtype=np.uint8)
    hud[:] = (18, 18, 18)
    luma_txt = "" if luma is None else " | luma: {:.0f}".format(luma)
    lines = [
        "Armor Detection | Lock: {} | {} | stab: {} | targets: {}".format(
            lock.upper(), "undistorted" if calib_on else "raw",
            "on" if stab_on else "off", count),
        "FPS: {:.1f} | infer: {:.1f} ms | conf: {:.2f} | imgsz: {}{}".format(
            fps, infer_ms, args.conf, args.imgsz, luma_txt),
        "Keys: R=red  B=blue  A/Tab=cycle  S=save  Q=quit",
    ]
    for i, text in enumerate(lines):
        cv2.putText(hud, text, (10, 20 + i * 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (230, 230, 230), 1, cv2.LINE_AA)
    return np.vstack([hud, frame])


def print_detections(detections, frame_idx):
    if not detections:
        print("[frame {}] 未检测到目标".format(frame_idx))
        return
    for cls, conf, x1, y1, x2, y2, cx, cy in detections:
        print("[frame {}] {:<10s} conf={:.3f} box=[{:.0f},{:.0f},{:.0f},{:.0f}] center=({:.0f},{:.0f})".format(
            frame_idx, NAMES[cls], conf, x1, y1, x2, y2, cx, cy))


def handle_key(key, lock):
    """返回 (新的锁定模式, 是否退出)。"""
    if key in (ord("q"), 27):
        return lock, True
    if key in (ord("r"), ord("R")):
        return "red", False
    if key in (ord("b"), ord("B")):
        return "blue", False
    if key in (ord("a"), ord("A"), 9):  # A 或 Tab 循环切换
        return LOCK_CYCLE[(LOCK_CYCLE.index(lock) + 1) % len(LOCK_CYCLE)], False
    return lock, False


def run_camera(model, device, cam_id, maps):
    cap = cv2.VideoCapture(cam_id, BACKENDS[args.backend])
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头 index={} (backend={})，请检查设备占用或索引".format(
            cam_id, args.backend))
    # 免驱 USB 摄像头在 YUY2 下 720p 带宽吃紧，优先请求 MJPG 以提升采集帧率
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    if args.width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    configure_camera(cap)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    roi = parse_roi(args.roi, w, h)
    if maps is None and args.calib:
        maps = load_undistort_maps(args.calib, w, h)
    print("摄像头已打开: index={}, {}x{}, device={}, lock={}, calib={}, roi={}".format(
        cam_id, w, h, device, args.lock, bool(maps), roi))

    lock = args.lock
    stab = None if args.no_stabilize else TemporalStabilizer(
        window=args.stab_window, min_hits=args.stab_hits,
        iou_thr=args.stab_iou, hold_ratio=args.hold_ratio,
        smooth=args.stab_smooth)
    ema_fps = None
    frame_idx = 0
    saved = 0
    total_ms = 0.0
    capture_ms = 0.0
    wall_start = time.perf_counter()
    try:
        while True:
            tc = time.perf_counter()
            ret, frame = cap.read()
            capture_ms += (time.perf_counter() - tc) * 1000.0
            if not ret:
                print("读取帧失败，退出")
                break
            frame = apply_undistort(frame, maps)
            infer_img = frame[roi[1]:roi[3], roi[0]:roi[2]] if roi else frame
            luma = float(cv2.cvtColor(infer_img[::4, ::4], cv2.COLOR_BGR2GRAY).mean())
            t0 = time.perf_counter()
            results = model(infer_img, imgsz=args.imgsz, conf=args.conf,
                            device=device, verbose=False)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            total_ms += infer_ms
            fps = 1000.0 / max(infer_ms, 1e-3)
            ema_fps = fps if ema_fps is None else 0.8 * ema_fps + 0.2 * fps
            floor = args.conf * args.hold_ratio if stab else None
            candidates = filter_boxes(results[0], lock, floor)
            if roi:
                candidates = shift_boxes(candidates, roi[0], roi[1])
            if stab:
                detections = stab.update(candidates)
            else:
                detections = [d for d in candidates if d[1] >= args.conf]
            canvas = frame.copy()
            if roi and args.show_roi:
                cv2.rectangle(canvas, (roi[0], roi[1]), (roi[2], roi[3]), (0, 255, 0), 1)
            vis = draw_hud(draw_detections(canvas, detections),
                           ema_fps, infer_ms, lock, len(detections), bool(maps),
                           luma, bool(stab))
            if args.save:
                imwrite_unicode(os.path.join(SAVE_DIR, "armor_cam_{:03d}.jpg".format(frame_idx)), vis)
            if frame_idx % args.print_every == 0:
                print_detections(detections, frame_idx)
            if not args.no_show:
                cv2.imshow("Armor Detection", vis)
                key = cv2.waitKey(1) & 0xFF
                prev_lock = lock
                lock, quit_flag = handle_key(key, lock)
                if lock != prev_lock and stab:
                    stab.reset()
                if quit_flag:
                    break
                if key == ord("s"):
                    out = os.path.join(SAVE_DIR, "armor_cam_{}.jpg".format(int(time.time())))
                    imwrite_unicode(out, vis)
                    saved += 1
                    print("已保存当前帧: " + out)
            frame_idx += 1
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    wall_s = time.perf_counter() - wall_start
    avg_ms = total_ms / max(frame_idx, 1)
    avg_cap = capture_ms / max(frame_idx, 1)
    print("实时检测结束: 共 {} 帧，手动保存 {} 张".format(frame_idx, saved))
    print("性能: 平均采集 {:.1f} ms | 推理 {:.1f} ms (约 {:.1f} FPS) | 端到端 {:.1f} FPS".format(
        avg_cap, avg_ms, 1000.0 / max(avg_ms, 1e-3), frame_idx / max(wall_s, 1e-3)))


def run_image(model, device, path, maps):
    img = imread_unicode(path)
    if img is None:
        raise FileNotFoundError("无法读取图片: " + path)
    if maps is None and args.calib:
        maps = load_undistort_maps(args.calib, img.shape[1], img.shape[0])
    img = apply_undistort(img, maps)
    t0 = time.perf_counter()
    results = model(img, imgsz=args.imgsz, conf=args.conf, device=device, verbose=False)
    infer_ms = (time.perf_counter() - t0) * 1000.0
    detections = filter_boxes(results[0], args.lock)
    print_detections(detections, 0)
    vis = draw_hud(draw_detections(img.copy(), detections),
                   1000.0 / max(infer_ms, 1e-3), infer_ms, args.lock,
                   len(detections), bool(maps), stab_on=False)
    if args.save:
        out = os.path.join(SAVE_DIR, "armor_image_result.jpg")
        imwrite_unicode(out, vis)
        print("结果已保存: " + out)
    if not args.no_show:
        cv2.imshow("Armor Detection", vis)
        print("按任意键关闭窗口")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main():
    global args
    ap = argparse.ArgumentParser(description="RoboMaster 装甲板实时检测（红/蓝分类 + 锁定切换）")
    ap.add_argument("--source", default="0", help="摄像头索引(默认 0=外接 USB 广角相机；1=笔记本内置)或图片路径")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS, help="自训权重路径")
    ap.add_argument("--conf", type=float, default=0.30, help="置信度阈值，默认 0.30")
    ap.add_argument("--imgsz", type=int, default=640, help="推理输入尺寸，默认 640")
    ap.add_argument("--lock", choices=["all", "red", "blue"], default="all", help="初始锁定颜色")
    ap.add_argument("--width", type=int, default=1280, help="摄像头采集宽度，0 表示不设置")
    ap.add_argument("--height", type=int, default=720, help="摄像头采集高度，0 表示不设置")
    ap.add_argument("--calib", default="", help="可选相机标定 yaml，启用逐帧去畸变")
    ap.add_argument("--save", action="store_true", help="保存每帧/结果图到 results/scenarios")
    ap.add_argument("--no-show", action="store_true", help="不弹出窗口（自动化验证用）")
    ap.add_argument("--max-frames", type=int, default=0, help="最多处理帧数，0 表示不限")
    ap.add_argument("--print-every", type=int, default=10, help="每隔多少帧打印中心坐标")
    ap.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    ap.add_argument("--backend", choices=list(BACKENDS.keys()), default="dshow",
                    help="OpenCV 采集后端，默认 dshow（本机实测曝光可控）")
    ap.add_argument("--auto-exposure", action="store_true", help="开启自动曝光（默认锁定手动曝光）")
    ap.add_argument("--exposure", type=float, default=-4.0,
                    help="手动曝光值，DSHOW 有效范围约 -6~0，默认 -4")
    ap.add_argument("--auto-wb", action="store_true", help="开启自动白平衡（默认锁定手动色温）")
    ap.add_argument("--wb-temp", type=float, default=4600.0, help="手动白平衡色温，默认 4600")
    ap.add_argument("--gain", type=float, default=None, help="可选固定增益，不指定则不改动")
    ap.add_argument("--brightness", type=float, default=None, help="可选亮度偏移，不建议用于锁曝光")
    ap.add_argument("--no-stabilize", action="store_true", help="关闭多帧时序稳定（用于 A/B 对比）")
    ap.add_argument("--stab-window", type=int, default=6, help="时序稳定窗口帧数，默认 6")
    ap.add_argument("--stab-hits", type=int, default=2, help="确认输出所需命中帧数，默认 2")
    ap.add_argument("--stab-iou", type=float, default=0.15, help="轨迹匹配 IoU 阈值，默认 0.15")
    ap.add_argument("--hold-ratio", type=float, default=0.55,
                    help="已确认轨迹的低置信度续命比例，默认 0.55（阈值*比例）")
    ap.add_argument("--stab-smooth", type=float, default=0.45, help="稳定框坐标平滑系数，默认 0.45")
    ap.add_argument("--roi", default="", help="检测区域 x1,y1,x2,y2（归一化 0~1 或像素），排除视野外围误检")
    ap.add_argument("--show-roi", action="store_true", help="画面上绘制 ROI 边框用于位置校准")
    args = ap.parse_args()
    setup_utf8()

    import torch
    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.isfile(args.weights):
        raise FileNotFoundError("权重不存在: " + args.weights)
    model = YOLO(args.weights)
    print("已加载自训权重: " + args.weights)
    print("推理设备: {} | conf={} | imgsz={}".format(device, args.conf, args.imgsz))
    maps = load_undistort_maps(args.calib, args.width, args.height) if args.calib and not args.source.isdigit() else None
    if args.source.isdigit():
        run_camera(model, device, int(args.source), maps)
    else:
        run_image(model, device, args.source, maps)


if __name__ == "__main__":
    main()
