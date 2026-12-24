# -*- coding: utf-8 -*-
"""本地 YOLO 标注器后端（仅标准库，绑定 127.0.0.1）。

启动:
    & "D:\\kaohe\\.venv\\Scripts\\python.exe" -X utf8 "D:\\kaohe\\scripts\\annotator_server.py"

浏览器打开 http://127.0.0.1:8765
"""
import json
import mimetypes
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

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
HTML_PATH = os.path.join(ROOT, "scripts", "annotator.html")
SPLITS = ("train", "val", "test")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
PORT = 8765


def safe_split(s):
    return s if s in SPLITS else None


def safe_name(s):
    s = unquote(s)
    return os.path.basename(s) if s and ".." not in s and "/" not in s and "\\" not in s else None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, data, mime, code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        path = u.path
        q = parse_qs(u.query)

        if path in ("/", "/index.html"):
            with open(HTML_PATH, "rb") as f:
                return self.send_bytes(f.read(), "text/html; charset=utf-8")
        if path == "/api/list":
            split = safe_split(q.get("split", ["train"])[0])
            if not split:
                return self.send_json({"error": "invalid split"}, 400)
            d = os.path.join(IMG_ROOT, split)
            files = sorted(f for f in os.listdir(d) if f.lower().endswith(IMAGE_EXTS))
            return self.send_json({"split": split, "files": files})
        if path == "/api/classes":
            return self.send_json({"classes": ["red_armor", "blue_armor"]})
        parts = path.strip("/").split("/")
        if len(parts) == 3 and parts[0] == "image":
            split, name = safe_split(parts[1]), safe_name(parts[2])
            p = os.path.join(IMG_ROOT, split, name) if split and name else ""
            if p and os.path.isfile(p):
                mime = mimetypes.guess_type(p)[0] or "image/jpeg"
                with open(p, "rb") as f:
                    return self.send_bytes(f.read(), mime)
            return self.send_json({"error": "image not found"}, 404)
        if len(parts) == 3 and parts[0] == "label":
            split, name = safe_split(parts[1]), safe_name(parts[2])
            stem = os.path.splitext(name)[0] if name else ""
            p = os.path.join(LBL_ROOT, split, stem + ".txt") if split and stem else ""
            text = open(p, "r", encoding="utf-8-sig", errors="replace").read() if p and os.path.isfile(p) else ""
            return self.send_json({"text": text})
        return self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        parts = u.path.strip("/").split("/")
        if len(parts) != 3 or parts[0] != "label":
            return self.send_json({"error": "not found"}, 404)
        split, name = safe_split(parts[1]), safe_name(parts[2])
        stem = os.path.splitext(name)[0] if name else ""
        if not split or not stem:
            return self.send_json({"error": "invalid path"}, 400)
        length = int(self.headers.get("Content-Length", "0"))
        if length > 2 * 1024 * 1024:
            return self.send_json({"error": "too large"}, 413)
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            lines = data.get("lines", [])
            cleaned = []
            for item in lines:
                vals = [float(v) for v in item]
                if len(vals) != 5 or int(vals[0]) not in (0, 1):
                    return self.send_json({"error": "invalid label line"}, 400)
                c = int(vals[0])
                x, y, w, h = vals[1:]
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    return self.send_json({"error": "coordinate out of range"}, 400)
                cleaned.append("{} {:.6f} {:.6f} {:.6f} {:.6f}\n".format(c, x, y, w, h))
        except Exception as e:
            return self.send_json({"error": str(e)}, 400)
        p = os.path.join(LBL_ROOT, split, stem + ".txt")
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(cleaned)
        return self.send_json({"ok": True, "count": len(cleaned), "path": p})


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print("本地标注器已启动: http://127.0.0.1:{}".format(PORT))
    print("图片目录: " + IMG_ROOT)
    print("标签目录: " + LBL_ROOT)
    print("按 Ctrl+C 停止服务")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("服务已停止")


if __name__ == "__main__":
    main()
