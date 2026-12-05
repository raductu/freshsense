"""Write ILLUSTRATIVE (not measured) CNN results to results/sample/.

These exist only so the blog layout, tables and figures can be reviewed before
Clara's real training run. Every value is hand-set to a plausible range reported
in the literature for this dataset; every figure made from them is watermarked
"SAMPLE", and the blog shows a red SAMPLE badge until real results exist.

    python scripts/make_sample_cnn_results.py && python -m src.vision.plots --sample
"""
import json
from pathlib import Path

import numpy as np

CLASSES = ["freshapples", "freshbanana", "freshoranges", "rottenapples", "rottenbanana", "rottenoranges"]
SUPPORT = [395, 381, 388, 601, 530, 403]  # test-split sizes of the Kalluri dataset
TARGET_RECALL = {"mobilenetv2": [0.975, 0.990, 0.972, 0.978, 0.989, 0.965],
                 "efficientnetb0": [0.982, 0.992, 0.979, 0.983, 0.991, 0.973]}
rng = np.random.default_rng(7)
out = Path("results/sample"); out.mkdir(parents=True, exist_ok=True)

for arch, rec in TARGET_RECALL.items():
    cm = np.zeros((6, 6), int)
    for i, (n, r) in enumerate(zip(SUPPORT, rec)):
        ok = round(n * r); cm[i, i] = ok
        # errors mostly go to the same fruit with the other freshness state
        other = (i + 3) % 6; cm[i, other] = round((n - ok) * 0.7)
        rest = n - ok - cm[i, other]
        for j in rng.choice([k for k in range(6) if k not in (i, other)], rest):
            cm[i, j] += 1
    tp = np.diag(cm); prec = tp / cm.sum(0); recl = tp / cm.sum(1); f1 = 2 * prec * recl / (prec + recl)
    fresh = np.array([1, 1, 1, 0, 0, 0], bool)
    sp_tp = cm[~fresh][:, ~fresh].sum(); sp_fp = cm[fresh][:, ~fresh].sum(); sp_fn = cm[~fresh][:, fresh].sum()
    bp, br = sp_tp / (sp_tp + sp_fp), sp_tp / (sp_tp + sp_fn)
    food = [i % 3 for i in range(6)]
    food_ok = sum(cm[i, j] for i in range(6) for j in range(6) if food[i] == food[j])
    json.dump({
        "arch": arch, "data_kind": "sample", "separate_test_split": True, "n_test": int(cm.sum()),
        "class_names": CLASSES, "accuracy": float(tp.sum() / cm.sum()),
        "precision_macro": float(prec.mean()), "recall_macro": float(recl.mean()), "f1_macro": float(f1.mean()),
        "per_class": {c: {"precision": float(prec[i]), "recall": float(recl[i]), "f1": float(f1[i]),
                          "support": int(SUPPORT[i])} for i, c in enumerate(CLASSES)},
        "binary_spoiled": {"accuracy": float((cm[fresh][:, fresh].sum() + sp_tp) / cm.sum()),
                           "precision": float(bp), "recall": float(br), "f1": float(2 * bp * br / (bp + br))},
        "food_recognition_accuracy": float(food_ok / cm.sum()), "confusion_matrix": cm.tolist(),
        "latency_ms_per_image": {"mobilenetv2": 18.0, "efficientnetb0": 31.0}[arch], "device": "sample",
        "params": {"mobilenetv2": 2265670, "efficientnetb0": 4057257}[arch],
        "train_time_s": {"mobilenetv2": 1500, "efficientnetb0": 2400}[arch],
    }, open(out / f"cnn_metrics_{arch}.json", "w"), indent=2)

    ep = 14; head = 8; t = np.arange(1, ep + 1)
    top = 0.985 if arch == "efficientnetb0" else 0.978
    val = top - 0.12 * np.exp(-t / 2.2) + np.where(t > head, 0.006, 0) + rng.normal(0, 0.003, ep)
    tr = val + 0.004 + 0.002 * t / ep
    json.dump({"accuracy": np.clip(tr, 0, 1).round(4).tolist(), "val_accuracy": np.clip(val, 0, 1).round(4).tolist(),
               "head_epochs": head, "pretrained": True}, open(out / f"history_{arch}.json", "w"), indent=2)
print("SAMPLE results written to", out)
