#!/usr/bin/env python3
"""Download the external keystroke datasets of the fairness audit into ~/kl/data/raw/<name>/ (gitignored).

    python -I scripts/download_datasets.py [--only nqmitcsxpd tappy]

* nqmitcsxpd  neuroQWERTY MIT-CSXPD v1.0.0, PhysioNet, ODC-By 1.0  (https://physionet.org/content/nqmitcsxpd/1.0.0/)
* tappy       Tappy Keystroke Data v1.0.0, PhysioNet, ODC-By 1.0    (https://physionet.org/content/tappy/1.0.0/)
* kvc         NOT downloaded (registration needed; the user places it in ~/kl/data/raw/kvc). Reported only.

Every file is checked against PhysioNet's SHA256SUMS.txt; zip archives are extracted into <name>/extracted/ with a
path check (no absolute paths or '..'). The downloaded material is data: nothing in it is executed (nqDataLoader.py
is kept for reference only). Repo ``data/raw/<name>`` becomes a symlink to the download folder. Re-running skips
files whose hash already matches. Writes <name>/DOWNLOAD_INFO.json (URLs, sizes, SHA-256, time).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEST_ROOT = Path.home() / "kl" / "data" / "raw"
DATASETS = {
    "nqmitcsxpd": {"base": "https://physionet.org/files/nqmitcsxpd/1.0.0/",
                   "files": ["neuroQWERTY.zip", "nqDataLoader.py", "readme.ipynb"], "license": "ODC-By 1.0"},
    "tappy": {"base": "https://physionet.org/files/tappy/1.0.0/",
              "files": ["Archived-Data.zip", "Archived-users.zip"], "license": "ODC-By 1.0"},
}
UA = "keystroke-liveness-research-download/1.0"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url: str, path: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    tmp = path.with_name(path.name + ".part")
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            fh.write(b)
    tmp.replace(path)


def read_sums(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            h, name = line.split(maxsplit=1)
            out[name.lstrip("*").strip()] = h
    return out


def safe_extract(zpath: Path, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            target = (dest / info.filename).resolve()
            if info.filename.startswith("/") or ".." in Path(info.filename).parts or not str(target).startswith(str(root)):
                raise RuntimeError(f"unsafe path in {zpath.name}: {info.filename!r}")
        z.extractall(dest)
        return len(z.infolist())


def download(name: str) -> dict:
    spec = DATASETS[name]
    d = DEST_ROOT / name
    dl = d / "download"
    dl.mkdir(parents=True, exist_ok=True)
    fetch(spec["base"] + "SHA256SUMS.txt", dl / "SHA256SUMS.txt")
    sums = read_sums(dl / "SHA256SUMS.txt")
    info = {"dataset": name, "source": spec["base"], "license": spec["license"],
            "downloaded_at": dt.datetime.now().isoformat(timespec="seconds"), "files": {}}
    for f in spec["files"]:
        p = dl / f
        if f not in sums:
            raise RuntimeError(f"{f} is not listed in {name}/SHA256SUMS.txt")
        if not (p.exists() and sha256(p) == sums[f]):
            print(f"[{name}] downloading {f} ...", flush=True)
            fetch(spec["base"] + f, p)
        got = sha256(p)
        if got != sums[f]:
            raise RuntimeError(f"{name}/{f}: SHA-256 {got} != published {sums[f]}")
        entry = {"bytes": p.stat().st_size, "sha256": got, "verified": True}
        if f.endswith(".zip"):
            entry["extracted_entries"] = safe_extract(p, d / "extracted" / p.stem)
        info["files"][f] = entry
        print(f"[{name}] {f}: {entry['bytes']:,} bytes, SHA-256 verified", flush=True)
    (d / "DOWNLOAD_INFO.json").write_text(json.dumps(info, indent=2))
    link = REPO / "data" / "raw" / name
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(d)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(DATASETS))
    args = ap.parse_args()
    for name in args.only or list(DATASETS):
        download(name)
    kvc = DEST_ROOT / "kvc"
    has_kvc = kvc.is_dir() and any(kvc.iterdir())
    print(f"[kvc] {'present at ' + str(kvc) if has_kvc else 'not present (' + str(kvc) + ' missing or empty): skipped'}")
    sys.exit(0)


if __name__ == "__main__":
    main()
