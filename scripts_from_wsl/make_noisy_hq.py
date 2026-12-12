import os, sys, pickle, shutil
import numpy as np, cv2

src = os.path.expanduser(sys.argv[1])
kind = sys.argv[2]
level = float(sys.argv[3])
dst = f"{src}_{kind}{sys.argv[3]}"
os.makedirs(dst, exist_ok=True)
rng = np.random.default_rng(0)

def degrade(img):
    if kind == "noise":
        out = img.astype(np.float32) + rng.normal(0, level, img.shape)
        return np.clip(out, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (0, 0), level)

for name in os.listdir(src):
    p = os.path.join(src, name)
    if not name.endswith(".bin"):
        if os.path.isfile(p):
            shutil.copy(p, os.path.join(dst, name))
        continue
    with open(p, "rb") as f:
        bins, issame = pickle.load(f, encoding="bytes")
    new = []
    for b in bins:
        arr = np.frombuffer(b, np.uint8) if isinstance(b, (bytes, bytearray)) else np.asarray(b, dtype=np.uint8).ravel()
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        new.append(cv2.imencode(".png", degrade(img))[1].tobytes())
    with open(os.path.join(dst, name), "wb") as f:
        pickle.dump((new, issame), f)
    print(name, len(new), "done")
print("saved to", dst)
