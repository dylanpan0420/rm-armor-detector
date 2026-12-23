import os
import sys

if os.name == "nt":
    import ctypes
    ctypes.windll.kernel32.SetConsoleOutputCP(65001)
    ctypes.windll.kernel32.SetConsoleCP(65001)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\kaohe"
PY = sys.executable
ok = True


def check(label, cond, detail=""):
    global ok
    status = "PASS" if cond else "FAIL"
    if not cond:
        ok = False
    print(f"[{status}] {label}" + (f" - {detail}" if detail else ""))


dirs = [
    "configs", "datasets/armor/raw",
    "datasets/armor/images/train", "datasets/armor/images/val", "datasets/armor/images/test",
    "datasets/armor/labels/train", "datasets/armor/labels/val", "datasets/armor/labels/test",
    "src", "scripts", "weights", "results/compare", "results/scenarios", "docs",
]
missing = [d for d in dirs if not os.path.isdir(os.path.join(ROOT, d))]
check("目录骨架", not missing, "缺失: " + ", ".join(missing) if missing else f"{len(dirs)} 个目录齐全")

files = ["requirements.txt", "configs/data.yaml", "weights/yolov8n.pt", "docs/progress.html"]
missing_f = [f for f in files if not os.path.isfile(os.path.join(ROOT, f))]
check("关键文件", not missing_f, "缺失: " + ", ".join(missing_f) if missing_f else ", ".join(files))

with open(os.path.join(ROOT, "configs/data.yaml"), encoding="utf-8") as f:
    cfg = f.read()
check("data.yaml 路径", "D:/kaohe/datasets/armor" in cfg and "red_armor" in cfg and "blue_armor" in cfg,
      "path 与 2 个类别正确")

try:
    import torch, torchvision, cv2, ultralytics, numpy, matplotlib, pandas
    check("依赖导入", True, f"torch {torch.__version__}, torchvision {torchvision.__version__}, "
          f"opencv {cv2.__version__}, ultralytics {ultralytics.__version__}")
    check("CUDA 可用", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "未检测到 GPU")
    from ultralytics import YOLO
    model = YOLO(os.path.join(ROOT, "weights/yolov8n.pt"))
    res = model(numpy.zeros((640, 640, 3), dtype=numpy.uint8), verbose=False)
    check("YOLO 权重加载与推理", len(res) == 1)
except Exception as e:
    check("依赖 / GPU / 推理", False, f"{type(e).__name__}: {e}")

expected_py = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
check("解释器路径", os.path.normcase(PY) == os.path.normcase(expected_py), PY)

print("\n" + ("全部检查通过，环境完整。" if ok else "存在未通过项，请按上方 FAIL 处理。"))
sys.exit(0 if ok else 1)
