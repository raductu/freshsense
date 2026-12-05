"""Inject the latest results, team metadata and video link into index.html (owner: Sygne).

Run from the repository root after any training run or metadata change:

    python scripts/update_blog.py
    python scripts/update_blog.py --video https://youtu.be/XXXXXXXXXXX

What it does
  * AUTO:members   <- docs/members.json (names, department, university, email)
  * AUTO:video     <- --video argument or members.json "video_url" (embed + printed link)
  * AUTO:cnn_table <- results/cnn_metrics_<arch>.json  (falls back to results/sample/, flagged SAMPLE)
  * AUTO:reg_table <- results/regression_metrics.json
  * every <span data-key="..."> in the text gets its number from the same JSON files

It never touches anything outside those markers, so hand-written text is safe.
"""
from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHS = {"mobilenetv2": "MobileNetV2", "efficientnetb0": "EfficientNetB0"}


def pct(x):
    return f"{100 * x:.1f}%"


def todo(text: str) -> str:
    t = html.escape(text)
    return f'<span class="todo">{t}</span>' if "[" in text else t


def replace_block(doc: str, name: str, content: str) -> str:
    pat = re.compile(rf"(<!-- AUTO:{name}\b[^>]*-->)(.*?)(<!-- /AUTO:{name} -->)", re.S)
    if not pat.search(doc):
        raise SystemExit(f"marker AUTO:{name} not found in index.html")
    return pat.sub(lambda m: f"{m.group(1)}\n{content}\n  {m.group(3)}", doc)


# --------------------------------------------------------------------------- members / video
def members_block(meta: dict) -> str:
    rows = []
    for m in meta["members"]:
        rows.append(f'    <div class="author"><span class="name">{todo(m["name"])}</span>'
                    f'<span>{todo(m["department"])}</span><span>{todo(meta["university"])}</span>'
                    f'<span>{todo(m["email"])}</span></div>')
    return '  <div class="authors">\n' + "\n".join(rows) + "\n  </div>"


def video_block(url: str) -> str:
    if not url:
        return ('  <div class="video">\n    <p><strong>Video presentation &amp; demo (YouTube, unlisted):</strong>\n'
                '      <a class="todo" href="https://youtu.be/VIDEO_ID">https://youtu.be/VIDEO_ID &mdash; link added after recording</a></p>\n  </div>')
    m = re.search(r"(?:youtu\.be/|v=|embed/|shorts/)([\w-]{11})", url)
    embed = (f'\n    <iframe src="https://www.youtube.com/embed/{m.group(1)}" title="FreshSense video" '
             f'allow="accelerometer; encrypted-media; picture-in-picture" allowfullscreen></iframe>') if m else ""
    u = html.escape(url)
    return (f'  <div class="video">\n    <p><strong>Video presentation &amp; demo (YouTube, unlisted):</strong> '
            f'<a href="{u}">{u}</a></p>{embed}\n  </div>')


# --------------------------------------------------------------------------- CNN
def load_cnn():
    runs, kind = {}, "real"
    for a in ARCHS:
        f = ROOT / "results" / f"cnn_metrics_{a}.json"
        if f.exists():
            runs[a] = json.loads(f.read_text())
    if not runs:
        kind = "sample"
        for a in ARCHS:
            f = ROOT / "results" / "sample" / f"cnn_metrics_{a}.json"
            if f.exists():
                runs[a] = json.loads(f.read_text())
    elif any(r.get("data_kind") == "smoke" for r in runs.values()):
        kind = "smoke"
    return runs, kind


def cnn_values_and_table(runs: dict, kind: str):
    v = {}
    if not runs:
        return v, '  <p class="status-line">No CNN results yet.</p>'
    best = max(runs, key=lambda a: runs[a]["f1_macro"])
    for a, r in runs.items():
        v[f"cnn.{a}.accuracy"] = pct(r["accuracy"])
        v[f"cnn.{a}.f1_macro"] = f"{r['f1_macro']:.3f}"
        v[f"cnn.{a}.latency"] = f"{r['latency_ms_per_image']:.0f}"
    v["cnn.best.food_acc"] = pct(runs[best]["food_recognition_accuracy"])
    v["cnn.best.spoiled_recall"] = pct(runs[best]["binary_spoiled"]["recall"])
    if "mobilenetv2" in runs and "efficientnetb0" in runs:
        v["cnn.param_ratio"] = f"{runs['efficientnetb0']['params'] / runs['mobilenetv2']['params']:.1f}"
    v["cnn.flag"] = {
        "sample": '<span class="sample-badge">SAMPLE</span> The CNN numbers and Fig. 2&ndash;4 are illustrative '
                  'placeholders that show the layout; they are replaced automatically after the real training run '
                  '(<code>python scripts/update_blog.py</code>).',
        "smoke": '<span class="sample-badge">SMOKE TEST</span> These numbers come from a tiny synthetic image set '
                 'used to test the code, not from the real dataset.',
        "real": f'<span class="real-badge">MEASURED</span> Results of our training run on the Kalluri test split '
                f'({runs[best]["n_test"]} images, {runs[best].get("device", "")}).',
    }[kind]

    rows = [("Accuracy", "accuracy", pct), ("Precision (macro)", "precision_macro", pct),
            ("Recall (macro)", "recall_macro", pct), ("F1-score (macro)", "f1_macro", lambda x: f"{x:.3f}")]
    head = "".join(f"<th>{ARCHS[a]}</th>" for a in runs)
    body = []

    def row(label, getter, fmt, higher_better=True):
        vals = {a: getter(r) for a, r in runs.items()}
        bestv = (max if higher_better else min)(vals.values())
        cells = "".join(f'<td class="{"best" if vals[a] == bestv and len(runs) > 1 else ""}">{fmt(vals[a])}</td>'
                        for a in runs)
        body.append(f"<tr><td>{label}</td>{cells}</tr>")

    for label, k, fmt in rows:
        row(label, lambda r, k=k: r[k], fmt)
    row("Spoiled recall (binary)", lambda r: r["binary_spoiled"]["recall"], pct)
    row("Spoiled F1 (binary)", lambda r: r["binary_spoiled"]["f1"], lambda x: f"{x:.3f}")
    row("Food recognition acc.", lambda r: r["food_recognition_accuracy"], pct)
    row("Parameters (M)", lambda r: r["params"] / 1e6, lambda x: f"{x:.2f}", higher_better=False)
    row("Latency (ms / image)", lambda r: r["latency_ms_per_image"], lambda x: f"{x:.0f}", higher_better=False)
    badge = {"sample": " &ndash; SAMPLE VALUES", "smoke": " &ndash; SMOKE TEST", "real": ""}[kind]
    n = next(iter(runs.values()))["n_test"]
    table = (f'  <table class="ieee-table"><caption>Table IV<br><span class="sc">Test-set results of the CNN '
             f'classifiers (n = {n}){badge}</span></caption>\n'
             f'    <thead><tr><th>Metric</th>{head}</tr></thead>\n    <tbody>' + "".join(body) + "</tbody></table>")
    return v, table


# --------------------------------------------------------------------------- regression
def reg_values_and_table():
    f = ROOT / "results" / "regression_metrics.json"
    if not f.exists():
        return {}, '  <p class="status-line">No regression results yet.</p>'
    d = json.loads(f.read_text())
    v = {"reg.best": d["best_model"], "reg.n_rows": f"{d['n_rows']:,}".replace(",", "&nbsp;"),
         "reg.n_train": str(d["n_train"]), "reg.n_test": str(d["n_test"]),
         "reg.target_mean": f"{d['target_mean_days']:.1f}",
         "reg.target_median": f"{d.get('target_median_days', 0):.1f}",
         "reg.share_spoiled": f"{100 * d.get('share_already_spoiled', 0):.0f}"}
    for name, m in d["models"].items():
        v[f"reg.{name}.MAE"] = f"{m['MAE']:.2f}"
        v[f"reg.{name}.RMSE"] = f"{m['RMSE']:.2f}"
        v[f"reg.{name}.R2"] = f"{m['R2']:.3f}"
        v[f"reg.{name}.time"] = f"{m['train_time_s']:.0f}"
    for food, mae in d.get("best_model_MAE_by_food", {}).items():
        v[f"reg.food.{food}"] = f"{mae:.2f}"
    kind = d.get("data_kind", "simulated")
    v["reg.flag"] = ('<span class="real-badge">MEASURED</span> Real run of <code>src/tabular/train_regression.py</code> on the '
                     + ("<strong>simulated</strong> dataset of Section II-B." if kind == "simulated"
                        else "real observation log."))

    models = d["models"]
    best_mae = min(m["MAE"] for n, m in models.items() if "baseline" not in n)
    body = []
    order = [n for n in models if "baseline" not in n] + [n for n in models if "baseline" in n]
    for n in order:
        m = models[n]; cls = ' class="best"' if m["MAE"] == best_mae else ""
        bp = ", ".join(f"{k}={val}" for k, val in m["best_params"].items()) or "&ndash;"
        cv = f"{m['cv_MAE']:.2f}" if m.get("cv_MAE") is not None else "&ndash;"
        label = n.replace(" (baseline)", "<sup>*</sup>")
        body.append(f"<tr{cls}><td>{label}</td><td>{m['MAE']:.2f}</td><td>{m['RMSE']:.2f}</td>"
                    f"<td>{m['R2']:.3f}</td><td>{cv}</td></tr>")
    params = "; ".join(f"<b>{n}</b>: " + ", ".join(f"{k}={val}" for k, val in models[n]["best_params"].items())
                       for n in order if models[n]["best_params"])
    table = ('  <table class="ieee-table"><caption>Table V<br><span class="sc">Shelf-life regression on the test set '
             f'(n = {d["n_test"]}, {kind} data); errors in days</span></caption>\n'
             '    <thead><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>R²</th><th>CV MAE</th></tr></thead>\n'
             '    <tbody>' + "".join(body) + '</tbody></table>\n'
             f'  <p class="status-line"><sup>*</sup>Linear regression baseline, untuned. Selected hyper-parameters &ndash; {params}.</p>')
    return v, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="YouTube URL of the group video")
    ap.add_argument("--html", default=str(ROOT / "index.html"))
    a = ap.parse_args()

    meta_path = ROOT / "docs" / "members.json"
    meta = json.loads(meta_path.read_text())
    if a.video:
        meta["video_url"] = a.video
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

    doc = Path(a.html).read_text(encoding="utf-8")
    doc = replace_block(doc, "members", members_block(meta))
    doc = replace_block(doc, "video", video_block(meta.get("video_url", "")))

    runs, kind = load_cnn()
    cv, ctable = cnn_values_and_table(runs, kind)
    rv, rtable = reg_values_and_table()
    doc = replace_block(doc, "cnn_table", ctable)
    doc = replace_block(doc, "reg_table", rtable)

    values = {**cv, **rv}
    for key, val in values.items():
        if key.endswith("flag"):
            continue
        doc = re.sub(r'(<span data-key="' + re.escape(key) + r'">)([^<]*)(</span>)',
                     lambda m, val=val: m.group(1) + val + m.group(3), doc)

    # flag spans may contain nested spans: replace everything up to the closing </span></p>
    for key in ("cnn.flag", "reg.flag"):
        if key in values:
            doc = re.sub(r'(<span data-key="' + re.escape(key) + r'">)(.*?)(</span></p>)',
                         lambda m: m.group(1) + values[key] + m.group(3), doc, flags=re.S)

    Path(a.html).write_text(doc, encoding="utf-8")
    n_todo = doc.count('class="todo"')
    print(f"index.html updated (CNN results: {kind}; {len(values)} values injected).",
          f"{n_todo} placeholder(s) still highlighted in yellow." if n_todo else "No placeholders left.")
    missing = sorted(set(re.findall(r'data-key="([^"]+)">[^<]*\u2013', doc)))
    if missing:
        print("Keys without data:", ", ".join(missing))


if __name__ == "__main__":
    main()
