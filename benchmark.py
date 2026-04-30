"""Benchmark equalize_image: run before and after the fix."""
import time
import numpy as np
from Improved_Equalization import equalize_image

SIZES = [
    ("small  (256×256)",   256,  256),
    ("medium (1024×768)",  768, 1024),
    ("large  (2048×2048)", 2048, 2048),
]
REPEATS = 5

rng = np.random.default_rng(42)

print(f"{'Image size':<24} {'mean ms':>10} {'min ms':>10} {'max ms':>10}")
print("-" * 58)
for label, h, w in SIZES:
    img = rng.integers(0, 256, (h, w), dtype=np.uint8)
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        equalize_image(img)
        times.append((time.perf_counter() - t0) * 1000)
    print(f"{label:<24} {sum(times)/len(times):>10.1f} {min(times):>10.1f} {max(times):>10.1f}")
