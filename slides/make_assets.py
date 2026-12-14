"""Export real data from the trained models for the HTML presentation.

Run after the notebooks:  python slides/make_assets.py
Writes slides/assets/data.js, which defines window.DECK_DATA. All slide visuals
(images, feature maps, votes, predictions) are drawn from this file.
"""
import json
import os
import re
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import joblib
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "slides" / "assets"
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
rng = np.random.default_rng(7)

d = np.load(ROOT / "data" / "processed.npz")
X_train, y_train, X_test, y_test = d["X_train"], d["y_train"], d["X_test"], d["y_test"]
cnn = tf.keras.models.load_model(ROOT / "models" / "cnn.keras")
rf = joblib.load(ROOT / "models" / "random_forest.joblib")
svm = joblib.load(ROOT / "models" / "svm.joblib")


def u8(img):
    """28x28 float [0,1] -> flat list of ints 0..255."""
    return [int(round(v)) for v in (np.asarray(img).ravel() * 255)]


def norm_map(m):
    m = np.maximum(m, 0)
    mx = m.max()
    return [int(round(v)) for v in (m / mx * 255 if mx > 0 else m).ravel()]


# ---------------------------------------------------------------- predictions
proba = cnn.predict(X_test.reshape(-1, 28, 28, 1), verbose=0)
cnn_pred = proba.argmax(1)
rf_pred = rf.predict(X_test)
svm_pred = svm.predict(X_test)

# ---------------------------------------------------------------- samples per class
samples = {}
for c in range(10):
    idx = np.where(y_train == c)[0]
    samples[c] = [u8(X_train[i]) for i in rng.choice(idx, 6, replace=False)]

# ---------------------------------------------------------------- hero image: a confidently-correct sneaker
cand = np.where((y_test == 7) & (cnn_pred == 7) & (rf_pred == 7) & (svm_pred == 7))[0]
hero_i = int(cand[np.argmax(proba[cand, 7])])
hero = X_test[hero_i]

# ---------------------------------------------------------------- CNN walkthrough for the hero image
layers = cnn.layers
inp = tf.keras.Input(shape=(28, 28, 1))
x, outs = inp, {}
for i, layer in enumerate(layers):
    x = layer(x)
    outs[i] = x
probe = tf.keras.Model(inp, [outs[0], outs[5], outs[6], outs[9]])
a0, a5, a6, a9 = [o.numpy()[0] for o in probe(hero.reshape(1, 28, 28, 1))]


def pick_maps(act, k):
    scores = act.reshape(-1, act.shape[-1]).std(0)
    order = np.argsort(scores)[::-1][:k]
    return [int(i) for i in order]


m0 = pick_maps(a0, 6)
m5 = pick_maps(a5, 6)
m6 = pick_maps(a6, 8)
kern = layers[0].get_weights()[0]  # (3,3,1,32)
walk = {
    "conv1": [norm_map(a0[:, :, i]) for i in m0], "conv1_size": 28,
    "conv1_kernels": [[round(float(v), 3) for v in kern[:, :, 0, i].ravel()] for i in m0],
    "conv1_bias": [round(float(layers[0].get_weights()[1][i]), 3) for i in m0],
    "conv2": [norm_map(a5[:, :, i]) for i in m5], "conv2_size": 14,
    "pool2": [norm_map(a6[:, :, i]) for i in m6], "pool2_size": 7,
    "dense": [round(float(v), 3) for v in a9],
    "probs": [round(float(v), 4) for v in proba[hero_i]],
}

# ---------------------------------------------------------------- Random Forest: importance + votes
imp = rf.feature_importances_
imp_map = [int(round(v)) for v in imp / imp.max() * 255]


def rf_votes(img):
    votes = np.zeros(10, int)
    for t in rf.estimators_:
        votes[int(t.predict(img.reshape(1, -1))[0])] += 1
    return votes.tolist()


shirt_amb = np.where((y_test == 6) & (rf_pred != 6))[0]
amb_i = int(shirt_amb[0])
# the questions one tree asks about the hero image (first 5 splits on its path)
tree = rf.estimators_[0].tree_
node, path = 0, []
while tree.children_left[node] != -1 and len(path) < 5:
    f, thr = int(tree.feature[node]), float(tree.threshold[node])
    val = float(hero[f])
    left = val <= thr
    path.append({"row": f // 28, "col": f % 28, "thr": int(np.floor(thr * 255 + 1e-6)),
                 "val": int(round(val * 255)), "le": bool(left)})
    node = tree.children_left[node] if left else tree.children_right[node]

rf_info = {"importance": imp_map, "n_trees": len(rf.estimators_), "tree_path": path,
           "hero_votes": rf_votes(hero),
           "amb_img": u8(X_test[amb_i]), "amb_votes": rf_votes(X_test[amb_i]), "amb_true": 6,
           "depth": rf.get_params()["max_depth"]}

# ---------------------------------------------------------------- SVM: PCA components + 2D map
pca = svm.named_steps["pca"]
comps = pca.components_[:6]
pca_imgs = [[int(round(v)) for v in (c / np.abs(c).max() * 100)] for c in comps]
rng.choice(len(X_test), 1500, replace=False)  # kept so later random picks stay the same
# Simplified 2-D illustration (not the real 50-D RBF model): TRAINING photos on the first two
# PCA axes, with a linear footwear-vs-rest boundary fitted on 20,000 training photos.
rng_map = np.random.default_rng(11)
fit_i = rng_map.choice(len(X_train), 20000, replace=False)
pts_i = fit_i[:1500]
Zfit = pca.transform(X_train[fit_i])[:, :2]
zmin, zmax = Zfit[:1500].min(0), Zfit[:1500].max(0)
Zfit = (Zfit - zmin) / (zmax - zmin)
Z = Zfit[:1500]
hero_xy = ((pca.transform(hero.reshape(1, -1))[0, :2] - zmin) / (zmax - zmin)).round(3).tolist()
from sklearn.svm import LinearSVC
ys = np.isin(y_train[fit_i], [5, 7, 9]).astype(int)
lin = LinearSVC(C=1.0, random_state=0).fit(Zfit, ys)
w, b = lin.coef_[0], lin.intercept_[0]
svm_info_line = {"w": [float(w[0]), float(w[1])], "b": float(b),
                 "acc": round(float(lin.score(Zfit, ys)), 3)}
print("2-D illustration: hero decision value", float(lin.decision_function([hero_xy])[0]),
      "train acc", svm_info_line["acc"])

hero_coefs = pca.transform(hero.reshape(1, -1))[0, :6] * (np.abs(comps).max(1))
svm_info = {"pca_imgs": pca_imgs, "line": svm_info_line,
            "hero_coefs": [round(float(v), 2) for v in hero_coefs], "hero_xy": hero_xy,
            "var50": round(float(pca.explained_variance_ratio_.sum()), 3),
            "points": [[round(float(a), 3), round(float(b), 3), int(y_train[i])] for (a, b), i in zip(Z, pts_i)],
            "n_sv": int(svm.named_steps["svc"].n_support_.sum())}

# ---------------------------------------------------------------- training history from notebook 03 output
nb = json.loads((ROOT / "notebooks" / "03_cnn_and_comparison.ipynb").read_text(encoding="utf-8"))
log = "".join("".join(o.get("text", "")) for c in nb["cells"] if c["cell_type"] == "code"
              for o in c.get("outputs", []) if o.get("output_type") == "stream")
hist = [{"acc": float(a), "val_acc": float(va), "loss": float(l), "val_loss": float(vl)}
        for a, l, va, vl in re.findall(
            r"accuracy: ([\d.]+) - loss: ([\d.]+) - val_accuracy: ([\d.]+) - val_loss: ([\d.]+)", log)]

# ---------------------------------------------------------------- demo gallery
correct = np.where((cnn_pred == y_test))[0]
wrong = np.where((cnn_pred != y_test))[0]
pick = list(rng.choice(correct, 22, replace=False)) + list(rng.choice(wrong, 8, replace=False))
rng.shuffle(pick)
gallery = []
for i in pick:
    top = np.argsort(proba[i])[::-1][:3]
    gallery.append({"img": u8(X_test[i]), "true": int(y_test[i]),
                    "cnn": [[int(k), round(float(proba[i][k]), 4)] for k in top],
                    "rf": int(rf_pred[i]), "svm": int(svm_pred[i])})

# Shirts the CNN called T-shirt
st = np.where((y_test == 6) & (cnn_pred == 0))[0][:5]
shirt_conf = [{"img": u8(X_test[i]), "p": round(float(proba[i][0]), 3)} for i in st]

summary = json.loads((ROOT / "results" / "summary.json").read_text())
data = {
    "classes": CLASSES,
    "samples": samples,
    "hero": {"img": u8(hero), "true": 7},
    "walk": walk,
    "rf": rf_info,
    "svm": svm_info,
    "history": hist,
    "results": summary["test_results"],
    "cnn_params": summary["cnn_params"],
    "confusion": confusion_matrix(y_test, cnn_pred).tolist(),
    "f1": {m: [round(float(v), 3) for v in vals] for m, vals in
           __import__("pandas").read_csv(ROOT / "results" / "per_class_f1.csv", index_col=0).items()},
    "gallery": gallery,
    "shirt_conf": shirt_conf,
}
(OUT / "data.js").write_text("window.DECK_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n",
                             encoding="utf-8")
print("wrote", OUT / "data.js", f"{(OUT / 'data.js').stat().st_size / 1024:.0f} KB",
      "| epochs parsed:", len(hist), "| hero probs max:", max(walk["probs"]),
      "| RF hero votes:", rf_info["hero_votes"], "| amb votes:", rf_info["amb_votes"])
