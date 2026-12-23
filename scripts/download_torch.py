import concurrent.futures
import os
import time
import urllib.request

URL = "https://download-r2.pytorch.org/whl/cu128/torch-2.11.0%2Bcu128-cp314-cp314-win_amd64.whl"
OUT = r"D:\kaohe\weights\torch-2.11.0+cu128-cp314-cp314-win_amd64.whl"
PART_DIR = OUT + ".parts"
CHUNK = 8 * 1024 * 1024
WORKERS = 16
RETRIES = 8


def total_size(url):
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Range"].split("/")[-1])


def fetch(idx, start, end):
    path = os.path.join(PART_DIR, f"{idx:05d}.part")
    want = end - start + 1
    if os.path.exists(path) and os.path.getsize(path) == want:
        return want
    for attempt in range(RETRIES):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=90) as r, open(path, "wb") as f:
                while True:
                    b = r.read(262144)
                    if not b:
                        break
                    f.write(b)
            if os.path.getsize(path) == want:
                return want
        except Exception as e:
            if attempt == RETRIES - 1:
                raise RuntimeError(f"chunk {idx} failed: {e}") from e
            time.sleep(1 + attempt)
    raise RuntimeError(f"chunk {idx} incomplete")


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    os.makedirs(PART_DIR, exist_ok=True)
    total = total_size(URL)
    tasks = []
    idx = 0
    for s in range(0, total, CHUNK):
        tasks.append((idx, s, min(s + CHUNK - 1, total - 1)))
        idx += 1
    print(f"total={total} bytes, chunks={len(tasks)}, workers={WORKERS}", flush=True)
    done_bytes = 0
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fetch, *t) for t in tasks]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            done_bytes += f.result()
            if i % 10 == 0 or i == len(tasks):
                dt = time.time() - t0
                print(f"{i}/{len(tasks)} chunks, {done_bytes/1048576:.0f} MB, "
                      f"{done_bytes/dt/1024:.0f} KB/s, elapsed {dt/60:.1f} min", flush=True)
    with open(OUT, "wb") as out:
        for idx, _, _ in tasks:
            with open(os.path.join(PART_DIR, f"{idx:05d}.part"), "rb") as f:
                while True:
                    b = f.read(1048576)
                    if not b:
                        break
                    out.write(b)
    assert os.path.getsize(OUT) == total, "size mismatch"
    print("DONE:", OUT, flush=True)


if __name__ == "__main__":
    main()
