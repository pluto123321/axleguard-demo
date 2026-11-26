import base64, json
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

SRC = Path("C:/Users/Pluto/Desktop/homework‘/cdt502")
OUT = SRC / "cdt502_outputs"
DEST = Path("C:/codex/qoder/axleguard/assets")
IMG = DEST / "img"
DEST.mkdir(parents=True, exist_ok=True)
for f in DEST.iterdir():
    if f.is_dir():
        import shutil; shutil.rmtree(f)
    else:
        f.unlink()
IMG.mkdir(parents=True, exist_ok=True)

meta = np.load(OUT / "phashes.npz", allow_pickle=False)
labels = {int(i): str(y).lower() == "positive" for i, y in enumerate(meta["labels"])}

train = np.load(OUT / "gray_train_(64, 64).npz")
model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=42))
y = np.array([labels[int(i)] for i in train["idx"]], dtype=int)
model.fit(train["X"], y)
sc, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]


def b64(a):
    return base64.b64encode(np.asarray(a, dtype=np.float32).reshape(-1).tobytes()).decode()


(DEST / "model.json").write_text(json.dumps({
    "side": 64, "features": int(lr.coef_.shape[1]),
    "mean": b64(sc.mean_), "scale": b64(sc.scale_),
    "coef": b64(lr.coef_[0]), "intercept": float(lr.intercept_[0]),
}), encoding="utf8")

test = np.load(OUT / "gray_test_(64, 64).npz")
order = [int(i) for i in test["idx"]]
proba = model.predict_proba(test["X"])[:, 1]
u8 = np.round(test["X"] * 255.0).astype(np.uint8)
assert np.abs(u8 / 255.0 - test["X"]).max() < 1e-4
samples = []
for n, idx in enumerate(order):
    src = Path(str(meta["paths"][idx]))
    if not src.exists():
        src = SRC / "Dataset" / ("Positive" if labels[idx] else "Negative") / (str(idx + 1).zfill(5) + ".jpg")
    Image.open(src).save(IMG / f"{n:03d}.jpg", "JPEG", quality=82, optimize=True)
    samples.append({"id": idx, "label": "crack" if labels[idx] else "no crack"})

(DEST / "inputs.bin").write_bytes(u8.tobytes())
(DEST / "samples.json").write_text(json.dumps(samples, separators=(",", ":")), encoding="utf8")
(DEST.parent / "reference.json").write_text(json.dumps(
    [{"id": s["id"], "label": s["label"], "score": float(p)} for s, p in zip(samples, proba)]), encoding="utf8")

print("samples", len(samples), "positive", sum(1 for s in samples if s["label"] == "crack"))
print("inputs.bin", (DEST / "inputs.bin").stat().st_size, "model.json", (DEST / "model.json").stat().st_size)
print("img dir MB", round(sum(f.stat().st_size for f in IMG.iterdir()) / 1e6, 2), "files", len(list(IMG.iterdir())))
