"""Download the cellBEBOP data (BioImage Archive) and models (Zenodo).

Files are listed in configs/data_manifest.tsv and saved under data/ with the
same folder structure as in the archives, which is what the configs in
configs/ expect:

    data/bia/datasets/<dataset>/...     images, labels and tables per recording
    data/bia/annotations/...            manual annotations
    data/zenodo/...                     models, CNN patches and annotations

Download only what a notebook needs with --notebook, or choose parts and
datasets yourself. Existing complete files are skipped, so an interrupted
download can be restarted with the same command.

Examples:
    python scripts/download_data.py --list
    python scripts/download_data.py --notebook 03
    python scripts/download_data.py --parts predictions labels --datasets CTRL1-EXP1 MO1-EXP1
    python scripts/download_data.py --notebook 01 --datasets CTRL2-EXP2 --dry-run
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

# Parts each notebook needs.
NOTEBOOK_PARTS = {
    "00": ["images", "cnn_annotations", "cnn_test", "model"],  # retrain (images of 5 datasets) and evaluate
    "01": ["images", "labels", "model", "predictions"],       # apply the CNN; compare with published predictions
    "02": ["predictions"],                                    # division rates
    "03": ["predictions", "labels"],                          # stability, densities, tissue growth
    "04": ["tracks", "labels", "predictions", "annotations"], # track-based events and validation
}
# Datasets used by notebook 00 (training and test recordings).
CNN_DATASETS = ["CTRL1-EXP1", "MO1-EXP1", "MO2-EXP1", "CTRL1-EXP2", "CTRL2-EXP2"]


def read_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def base_urls(sources: dict) -> dict:
    """Return the download base URL for each repository."""
    bia, zenodo = sources["bia"], sources["zenodo"]
    urls = {}
    if bia.get("base_url"):
        urls["bia"] = bia["base_url"].rstrip("/") + "/"
    elif "X" not in bia["accession"]:
        number = int(bia["accession"].removeprefix("S-BIAD"))
        urls["bia"] = (f"https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/{number % 1000:03d}/"
                       f"{bia['accession']}/Files/")
    if "X" not in str(zenodo["record"]):
        urls["zenodo"] = f"https://zenodo.org/records/{zenodo['record']}/files/"
    return urls


def file_url(base: str, repository: str, path: str) -> str:
    quoted = urllib.parse.quote(path)
    return base + quoted + ("?download=1" if repository == "zenodo" else "")


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while block := handle.read(2**24):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, target: Path, size: int | None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url) as response, partial.open("wb") as out:
        total = size or int(response.headers.get("Content-Length") or 0)
        done, shown = 0, -1
        while block := response.read(2**20):
            out.write(block)
            done += len(block)
            if total and (percent := 100 * done // total) != shown:
                shown = percent
                print(f"\r  {done / 1e9:6.2f} / {total / 1e9:.2f} GB ({percent}%)", end="", flush=True)
    print()
    partial.replace(target)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--notebook", choices=sorted(NOTEBOOK_PARTS), help="Download what this notebook needs")
    parser.add_argument("--parts", nargs="+", help="Parts to download (see --list)")
    parser.add_argument("--datasets", nargs="+", help="Only these datasets (files without a dataset are always included)")
    parser.add_argument("--list", action="store_true", help="List parts, datasets and sizes, then exit")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be downloaded")
    parser.add_argument("--manifest", type=Path, default=CONFIG_DIR / "data_manifest.tsv")
    parser.add_argument("--sources", type=Path, default=CONFIG_DIR / "data_sources.json")
    args = parser.parse_args()

    manifest = read_manifest(args.manifest)
    sources = json.loads(args.sources.read_text(encoding="utf-8"))

    if args.list:
        sizes: dict[str, int] = {}
        for row in manifest:
            sizes[row["part"]] = sizes.get(row["part"], 0) + int(row["size_bytes"] or 0)
        print("Parts (size if known):")
        for part, size in sorted(sizes.items()):
            print(f"  {part:16s} {size / 1e9:7.2f} GB" if size else f"  {part}")
        print("Datasets:", " ".join(sorted({r["dataset"] for r in manifest if r["dataset"]})))
        print("Notebooks:", "; ".join(f"{k}: {' '.join(v)}" for k, v in NOTEBOOK_PARTS.items()))
        return 0

    parts = set(args.parts or [])
    if args.notebook:
        parts |= set(NOTEBOOK_PARTS[args.notebook])
    if not parts:
        parser.error("choose --notebook or --parts (see --list)")
    datasets = set(args.datasets) if args.datasets else None
    if args.notebook == "00" and datasets is None:
        datasets = set(CNN_DATASETS)

    selected = [r for r in manifest if r["part"] in parts
                and (datasets is None or not r["dataset"] or r["dataset"] in datasets)]
    unknown = parts - {r["part"] for r in manifest}
    if unknown:
        parser.error(f"unknown parts: {sorted(unknown)}")

    urls = base_urls(sources)
    missing = sorted({r["repository"] for r in selected} - set(urls))
    if missing and not args.dry_run:
        print(f"The data are not published yet (coming soon): no download location for {missing}. "
              "Once they are published, configs/data_sources.json will hold the BioImage Archive "
              "accession and Zenodo record.")
        return 1

    for row in selected:
        local_dir = (CONFIG_DIR / sources[row["repository"]]["local_dir"]).resolve()
        target = local_dir / row["path"]
        size = int(row["size_bytes"]) if row["size_bytes"] else None
        done = target.exists() and (size is None or target.stat().st_size == size)
        print(("[skip] " if done else "[get]  ") + str(target))
        if args.dry_run:
            continue
        if not done:
            download(file_url(urls[row["repository"]], row["repository"], row["path"]), target, size)
            if row["md5"] and md5sum(target) != row["md5"]:
                target.unlink()
                print(f"  checksum mismatch, deleted {target}; please try again")
                return 1
        if target.suffix == ".zip" and not target.with_suffix("").exists():
            with zipfile.ZipFile(target) as archive:
                archive.extractall(target.with_suffix(""))
            print("  extracted to", target.with_suffix(""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
