"""
Standalone dataset downloader — no GPU, no notebook, no DGX required.

Re-fetches the five datasets from their original public sources so you can work
on any machine. Run it once on a new laptop and you have the same ./data tree
that lives on the DGX.

    pip install huggingface_hub pandas pillow gdown
    python download_datasets.py                 # everything
    python download_datasets.py --only utkface  # just one
    python download_datasets.py --data-root D:/genai-data

KinFaceW is the exception and cannot be automated: kinfacew.com has been down
since at least the start of this project, so there is no live source to fetch
from. The archives were recovered from the Internet Archive and have to be
copied across manually — see the instructions this script prints for that step.
They are ~6.6MB total, small enough to email to yourself.

Note on redistribution: these datasets carry academic-use terms, and TSKinFace's
maintainer specifically asks that it not be passed around. That is exactly why
this script re-downloads from source rather than bundling copies. Please don't
turn the result into a redistributable archive.
"""

import argparse
import io
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

DATASETS = ["utkface", "kinfacew", "tskinface", "cacd", "fgnet"]


def _count_files(path):
    return sum(len(files) for _, _, files in os.walk(path))


def _already_there(path, minimum, name):
    """Skip work that's already done. Uses a file-count floor rather than mere
    directory existence, so a half-finished download doesn't count as complete."""
    n = _count_files(path)
    if n >= minimum:
        print(f"  {name}: {n} files already present, skipping.")
        return True
    if n:
        print(f"  {name}: only {n} files (expected >={minimum}) — re-fetching.")
    return False


def get_utkface(root):
    """23,708 aligned+cropped faces, ~107MB. Filenames encode
    [age]_[gender]_[race]_[timestamp].jpg — the ethnicity labels make this the
    one you want for demographic-classifier work."""
    from huggingface_hub import hf_hub_download

    out = os.path.join(root, "utkface")
    os.makedirs(out, exist_ok=True)
    if _already_there(out, 20000, "UTKFace"):
        return

    # The original Google Drive folder from susanqq.github.io/UTKFace/ is dead
    # (404). This HF mirror exists because someone hit the same wall.
    tar_path = hf_hub_download(
        repo_id="py97/UTKFace-Cropped", repo_type="dataset", filename="UTKFace.tar.gz"
    )
    with tarfile.open(tar_path) as tf:
        tf.extractall(out)
    print(f"  UTKFace: {_count_files(out)} files -> {out}")


def get_tskinface(root):
    """~3,384 files: father+mother+child family groups, both source photos and
    per-person crops. The cropped/ tree is what the pipeline uses."""
    out = os.path.join(root, "tskinface")
    os.makedirs(out, exist_ok=True)
    if _already_there(out, 3000, "TSKinFace"):
        return

    file_id = "1qhxX4YrJRXvxrybxQo0yGhkwUdmen-js"
    zip_path = os.path.join(out, "TSKinFace.zip")
    # Newer gdown takes the id positionally; the old --id flag was removed.
    subprocess.run(["gdown", file_id, "-O", zip_path], check=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out)
    print(f"  TSKinFace: {_count_files(out)} files -> {out}")


def get_cacd(root):
    """PARTIAL: 8,000 of CACD's 163,446 images. The full 3.5GB original is on
    Google Drive but gets quota-throttled ("too many users have viewed or
    downloaded this file recently"). This mirror keeps the real
    [age]_[name]_[index].jpg naming, so age/identity parsing works unchanged if
    you later swap in the full set."""
    from huggingface_hub import hf_hub_download
    import pandas as pd
    from PIL import Image

    out = os.path.join(root, "cacd", "CACD2000")
    os.makedirs(out, exist_ok=True)
    if _already_there(out, 7900, "CACD"):
        return

    # Deliberately not using datasets.load_dataset() — it fails in some
    # environments with an internal huggingface_hub import error. Reading the
    # parquet directly avoids that dependency entirely.
    parquet = hf_hub_download(
        repo_id="34data/CACD", repo_type="dataset", filename="data.parquet"
    )
    df = pd.read_parquet(parquet)
    for _, row in df.iterrows():
        blob = row["image"]["bytes"] if isinstance(row["image"], dict) else row["image"]
        Image.open(io.BytesIO(blob)).save(os.path.join(out, row["filename"]))
    print(f"  CACD: {_count_files(out)} files (partial, 8k of 163,446) -> {out}")


def get_fgnet(root):
    """1,002 images / 82 subjects, ages 0-69. Filenames are [subject]A[age].jpg,
    so every image carries ground-truth age. Keep this HELD OUT of training — it
    is the evaluation set."""
    out = os.path.join(root, "fgnet")
    os.makedirs(out, exist_ok=True)
    if _already_there(out, 2000, "FG-NET"):
        return

    url = "http://yanweifu.github.io/FG_NET_data/FGNET.zip"
    zip_path = os.path.join(out, "FGNET.zip")
    urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out)
    print(f"  FG-NET: {_count_files(out)} files -> {out}")


def get_kinfacew(root):
    """Cannot be automated. kinfacew.com is down, so there is no live source.

    If the archives are sitting in your Downloads folder (or anywhere else on
    this machine), point KINFACEW_SRC at them and this will copy + extract.
    Otherwise it prints instructions and moves on rather than failing the run."""
    out = os.path.join(root, "kinfacew")
    os.makedirs(out, exist_ok=True)
    if _already_there(out, 3000, "KinFaceW"):
        return

    src = os.environ.get("KINFACEW_SRC") or os.path.join(
        os.path.expanduser("~"), "Downloads"
    )
    found = []
    if os.path.isdir(src):
        for f in os.listdir(src):
            if f.lower().startswith("kinfacew") and f.lower().endswith((".zip", ".rar")):
                found.append(os.path.join(src, f))

    if not found:
        print(f"""  KinFaceW: NOT FOUND (looked in {src})

    This one cannot be downloaded — kinfacew.com has been unreachable for the
    duration of this project, confirmed from three separate networks. The
    archives were recovered from the Internet Archive.

    They total ~6.6MB, so the easiest move is to email them to yourself, or drop
    them in Drive/OneDrive, from the machine that already has them. Look for:
        KinFaceW-I.zip   (or "KinFaceW-I (1).rar")
        KinFaceW-II.zip  (or "KinFaceW-II.rar")

    Then either put them in your Downloads folder and re-run this, or:
        set KINFACEW_SRC=C:\\path\\to\\folder     (Windows)
        export KINFACEW_SRC=/path/to/folder      (macOS/Linux)

    If you no longer have them anywhere, try the Wayback Machine:
        https://web.archive.org/web/2017/http://www.kinfacew.com/dataset/KinFaceW-I.rar
        https://web.archive.org/web/2017/http://www.kinfacew.com/dataset/KinFaceW-II.rar
    .rar needs `unrar` (not p7zip — its bundled RAR codec fails on these).
""")
        return

    for path in found:
        dest = os.path.join(out, os.path.basename(path))
        shutil.copy2(path, dest)
        if dest.lower().endswith(".zip"):
            with zipfile.ZipFile(dest) as zf:
                zf.extractall(out)
        else:
            try:
                subprocess.run(["unrar", "x", "-o+", dest, out], check=True)
            except (FileNotFoundError, subprocess.CalledProcessError):
                print(f"    copied {os.path.basename(path)} but could not extract it — "
                      f"install `unrar` (p7zip's RAR codec does not work on these).")
    print(f"  KinFaceW: {_count_files(out)} files -> {out}")


HANDLERS = {
    "utkface": get_utkface,
    "kinfacew": get_kinfacew,
    "tskinface": get_tskinface,
    "cacd": get_cacd,
    "fgnet": get_fgnet,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--only", choices=DATASETS, action="append",
                    help="fetch only this dataset (repeatable)")
    args = ap.parse_args()

    root = os.path.abspath(args.data_root)
    os.makedirs(root, exist_ok=True)
    targets = args.only or DATASETS

    print(f"Data root: {root}\n")
    failed = []
    for name in targets:
        print(f"[{name}]")
        try:
            HANDLERS[name](root)
        except Exception as e:
            # One dataset failing shouldn't abort the rest — network flakiness and
            # Drive throttling are common and worth retrying individually.
            print(f"  FAILED: {type(e).__name__}: {e}")
            failed.append(name)
        print()

    print("=" * 60)
    for name in DATASETS:
        p = os.path.join(root, name)
        print(f"  {name:12s} {_count_files(p):6d} files")
    if failed:
        print(f"\nFailed: {', '.join(failed)} — re-run with --only <name> to retry.")
        sys.exit(1)


if __name__ == "__main__":
    main()
