"""Telechargement du dataset d'images FreshSense (partie 1 : Donnees).

Dataset utilise
---------------
Sultana N., Jahan M., Uddin M. S. (2022). "Fresh and Rotten Fruits Dataset for
Machine-Based Evaluation of Fruit Quality", Mendeley Data, V1,
doi:10.17632/bdd69gyhv8.1 -- licence CC BY 4.0.
Article de description : Sultana, Jahan, Uddin, "An extensive dataset for
successful recognition of fresh and rotten fruits", Data in Brief 44 (2022)
108552, doi:10.1016/j.dib.2022.108552.

On ne telecharge que "Original Image.zip" (3 200 images, 16 classes x 200).
"Augmented Image.zip" (12 335 images) n'est PAS utilise : les images augmentees
sont derivees des originales, donc les melanger avec le jeu de test creerait une
fuite de donnees (la meme photo, tournee ou zoomee, en train et en test).
L'augmentation est refaite a la volee, sur le jeu d'entrainement seulement.

Usage (Colab / Kaggle / local) :
    python src/data/download_images.py --out data/raw
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

# URL et empreinte SHA-256 lues le 2 dec. 2026 via l'API publique Mendeley Data :
# https://data.mendeley.com/public-api/datasets/bdd69gyhv8/files?folder_id=root&version=1
ORIGINAL_ZIP = {
    "filename": "Original Image.zip",
    "url": (
        "https://data.mendeley.com/public-files/datasets/bdd69gyhv8/files/"
        "de93ba06-6a58-45e3-913d-837b2ae52acb/file_downloaded"
    ),
    "size": 2_794_170_228,
    "sha256": "f89d67d4c4b24810bcd8406db877db6b1ac9834cea0b0cb56d65acebe59e66ff",
}


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, expected_size: int) -> None:
    def progress(blocks: int, block_size: int, _total: int) -> None:
        done = min(blocks * block_size, expected_size)
        pct = 100 * done / expected_size
        sys.stdout.write(f"\r  {done / 1e9:5.2f} / {expected_size / 1e9:.2f} Go ({pct:5.1f} %)")
        sys.stdout.flush()

    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp, reporthook=progress)
    print()
    tmp.rename(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/raw"), help="dossier de sortie")
    ap.add_argument("--skip-checksum", action="store_true", help="ne pas verifier le SHA-256 (plus rapide)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    zip_path = args.out / ORIGINAL_ZIP["filename"]

    if zip_path.exists() and zip_path.stat().st_size == ORIGINAL_ZIP["size"]:
        print(f"Deja telecharge : {zip_path}")
    else:
        print(f"Telechargement de {ORIGINAL_ZIP['filename']} (~2,8 Go) depuis Mendeley Data...")
        download(ORIGINAL_ZIP["url"], zip_path, ORIGINAL_ZIP["size"])

    if not args.skip_checksum:
        print("Verification SHA-256...")
        digest = sha256_of(zip_path)
        if digest != ORIGINAL_ZIP["sha256"]:
            sys.exit(f"Empreinte inattendue : {digest} (attendu {ORIGINAL_ZIP['sha256']}). Supprimez le fichier et relancez.")
        print("  OK")

    extract_dir = args.out / "Original Image"
    if extract_dir.exists():
        print(f"Deja extrait : {extract_dir}")
    else:
        print("Extraction...")
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.namelist():
                # garde-fou contre les chemins absolus ou remontants dans l'archive
                if member.startswith("/") or ".." in Path(member).parts:
                    sys.exit(f"Chemin suspect dans l'archive : {member}")
            zf.extractall(args.out)

    classes = sorted(p.name for p in extract_dir.iterdir() if p.is_dir())
    counts = {c: sum(1 for _ in (extract_dir / c).glob("*")) for c in classes}
    print(f"{len(classes)} classes trouvees :")
    for c, n in counts.items():
        print(f"  {c:20s} {n}")
    print(f"Total : {sum(counts.values())} images")


if __name__ == "__main__":
    main()
