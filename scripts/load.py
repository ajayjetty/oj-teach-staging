"""Time the real local server with a generated image. At most two clients, so the machine stays usable."""
import io, json, platform, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

PORT, REQUESTS = 8799, 100
task = Path(sys.argv[1])
buffer = io.BytesIO()
Image.fromarray(np.random.default_rng(0).integers(0, 256, (300, 400, 3), dtype=np.uint8)).resize((1600, 1200)).save(buffer, "JPEG")
data, url = buffer.getvalue(), f"http://127.0.0.1:{PORT}"


def call(_):
    start = time.perf_counter()
    try:
        request = urllib.request.Request(url + "/predict", data, {"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(request, timeout=15) as response:
            ok = response.status == 200 and "label" in json.load(response)
    except OSError:
        ok = False
    return ok, (time.perf_counter() - start) * 1000


server = subprocess.Popen([sys.executable, "-m", "oj_teach.cli", "--task", str(task), "serve", "--port", str(PORT)], stdout=subprocess.DEVNULL)
try:
    for _ in range(100):
        try:
            urllib.request.urlopen(url + "/health", timeout=1).close()
            break
        except OSError:
            time.sleep(0.1)
    else:
        raise SystemExit("The server did not start.")
    if server.poll() is not None:
        raise SystemExit("Another program is using the port.")
    out = {"image": "generated 1600x1200 JPEG", "bytes": len(data), "platform": platform.platform(), "requests_each": REQUESTS}
    for clients in (1, 2):
        with ThreadPoolExecutor(clients) as pool:
            start = time.perf_counter()
            results = list(pool.map(call, range(REQUESTS)))
            seconds = time.perf_counter() - start
        times = [t for _, t in results]
        out[f"clients_{clients}"] = {"failed": sum(not ok for ok, _ in results), "requests_per_second": REQUESTS / seconds,
                                     "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}
finally:
    server.terminate()
    server.wait()
(task / "results" / "load.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
print(json.dumps(out))
