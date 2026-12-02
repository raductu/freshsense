"""Pretraitement des images FreshSense : decoupage train/val/test + redimensionnement.

Entree : dossier contenant une sous-dossier par classe (ex. "data/raw/Original Image"
avec FreshApple/, RottenApple/, ... produit par download_images.py).

Sortie (dans --out, par defaut data/processed) :
    train/<classe>/*.jpg, val/<classe>/*.jpg, test/<classe>/*.jpg
    manifest.csv      une ligne par image : chemin, split, classe, fruit, etat, hash
    stats.json        moyenne / ecart-type RGB calcules sur le TRAIN uniquement
    split_report.txt  effectifs par classe et par split

Choix (expliques dans docs/donnees_note_clara.md) :
* decoupage stratifie par classe 70 / 15 / 15, graine fixe (reproductible) ;
* les doublons exacts (meme contenu binaire) sont regroupes et places dans le
  meme split, pour eviter qu'une image identique soit a la fois en train et en test ;
* redimensionnement : cote le plus court -> --size, puis recadrage central carre ;
* la normalisation des pixels N'EST PAS figee sur disque : elle depend du reseau
  (MobileNetV2 attend [-1, 1], EfficientNet de Keras attend [0, 255]) et se fait au
  chargement (voir load_images.py). stats.json fournit la moyenne/ecart-type du
  train si l'on veut une normalisation "maison".

Usage :
    python src/data/prepare_images.py --src "data/raw/Original Image" --out data/processed
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_RE = re.compile(r"^(Fresh|Rotten)(.+)$")


def parse_class(name: str) -> tuple[str, str]:
    """'FreshApple' -> ('apple', 'fresh')."""
    m = CLASS_RE.match(name)
    if not m:
        raise ValueError(f"Nom de classe inattendu : {name!r} (attendu FreshXxx ou RottenXxx)")
    return m.group(2).lower(), m.group(1).lower()


def file_hash(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def resize_center_crop(img: Image.Image, size: int) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    img = img.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def split_groups(groups: list[list[Path]], ratios: tuple[float, float, float], rng: np.random.Generator) -> dict[str, list[list[Path]]]:
    """Decoupe une liste de groupes (doublons regroupes) selon les ratios."""
    order = rng.permutation(len(groups))
    n = len(groups)
    n_train = round(ratios[0] * n)
    n_val = round(ratios[1] * n)
    idx = {"train": order[:n_train], "val": order[n_train:n_train + n_val], "test": order[n_train + n_val:]}
    return {k: [groups[i] for i in v] for k, v in idx.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--size", type=int, default=224, help="taille des images de sortie (224 pour MobileNetV2 / EfficientNetB0)")
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quality", type=int, default=95, help="qualite JPEG de sortie")
    args = ap.parse_args()

    if abs(sum(args.ratios) - 1) > 1e-6:
        raise SystemExit("Les ratios doivent sommer a 1")

    rng = np.random.default_rng(args.seed)
    classes = sorted(p.name for p in args.src.iterdir() if p.is_dir())
    if not classes:
        raise SystemExit(f"Aucun sous-dossier de classe dans {args.src}")

    rows = []
    report = []
    n_dup_total = 0
    # accumulateurs pour moyenne / ecart-type du train (sur pixels dans [0, 1])
    s1 = np.zeros(3)
    s2 = np.zeros(3)
    npix = 0

    for cls in classes:
        fruit, state = parse_class(cls)
        files = sorted(p for p in (args.src / cls).iterdir() if p.suffix.lower() in IMG_EXT)
        by_hash: dict[str, list[Path]] = defaultdict(list)
        for f in files:
            by_hash[file_hash(f)].append(f)
        n_dup_total += len(files) - len(by_hash)
        groups = [by_hash[h] for h in sorted(by_hash)]
        splits = split_groups(groups, tuple(args.ratios), rng)

        counts = {}
        for split, grp_list in splits.items():
            out_dir = args.out / split / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            n = 0
            for grp in grp_list:
                h = file_hash(grp[0])
                for f in grp:
                    try:
                        with Image.open(f) as im:
                            orig_w, orig_h = im.size
                            img = resize_center_crop(im, args.size)
                    except Exception as e:  # image corrompue : on la signale et on continue
                        print(f"  ! image ignoree ({e}) : {f}")
                        continue
                    dst = out_dir / (f.stem.replace(" ", "_").replace("(", "").replace(")", "") + ".jpg")
                    img.save(dst, "JPEG", quality=args.quality)
                    if split == "train":
                        a = np.asarray(img, dtype=np.float64) / 255.0
                        s1 += a.sum(axis=(0, 1))
                        s2 += (a ** 2).sum(axis=(0, 1))
                        npix += a.shape[0] * a.shape[1]
                    rows.append({
                        "path": dst.relative_to(args.out).as_posix(),
                        "split": split, "class": cls, "fruit": fruit, "state": state,
                        "orig_width": orig_w, "orig_height": orig_h, "md5": h,
                    })
                    n += 1
            counts[split] = n
        report.append((cls, counts))
        print(f"{cls:20s} train={counts['train']:4d} val={counts['val']:4d} test={counts['test']:4d}")

    with open(args.out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    mean = s1 / npix
    std = np.sqrt(s2 / npix - mean ** 2)
    stats = {
        "size": args.size, "seed": args.seed, "ratios": list(args.ratios),
        "train_mean_rgb_0_1": mean.round(4).tolist(), "train_std_rgb_0_1": std.round(4).tolist(),
        "n_images": len(rows), "n_exact_duplicates_grouped": n_dup_total, "classes": classes,
    }
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2))

    with open(args.out / "split_report.txt", "w") as f:
        f.write(f"source={args.src} size={args.size} seed={args.seed} ratios={args.ratios}\n")
        f.write(f"doublons exacts regroupes : {n_dup_total}\n")
        for cls, c in report:
            f.write(f"{cls}\t{c['train']}\t{c['val']}\t{c['test']}\n")
        tot = {k: sum(c[k] for _, c in report) for k in ("train", "val", "test")}
        f.write(f"TOTAL\t{tot['train']}\t{tot['val']}\t{tot['test']}\n")
    print(f"Total : {len(rows)} images, doublons exacts regroupes : {n_dup_total}")
    print(f"Moyenne RGB train : {stats['train_mean_rgb_0_1']}  ecart-type : {stats['train_std_rgb_0_1']}")


if __name__ == "__main__":
    main()
