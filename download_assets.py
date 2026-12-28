"""
Download missing CrystaLLM assets into wanda_crystallm/data/ without touching
any existing directories:
  1. cifs_v1_val.tar.gz        (~36.2 MB) - validation split for calibration ablation
  2. cifs_v1_train.tar.gz      (~326.3 MB) - training split for stratified calibration (no leakage)
  3. crystallm_v1_large.tar.gz (~2.2 GB)   - CrystaLLM-Large (~200M) checkpoint
"""

from __future__ import annotations

import argparse
import tarfile
import time
from pathlib import Path

import requests

ZENODO_BASE = "https://zenodo.org/records/10642388/files"
ASSETS = [
    ("cifs_v1_val.tar.gz", "keep"),
    ("cifs_v1_train.tar.gz", "keep"),
    ("crystallm_v1_large.tar.gz", "tar"),
]


def download_file(url: str, dest: Path, force: bool = False, retries: int = 5) -> None:
    if dest.exists() and not force:
        print(f"[skip] {dest.name} already exists ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    if force and tmp_path.exists():
        tmp_path.unlink()

    for attempt in range(1, retries + 1):
        existing_size = tmp_path.stat().st_size if tmp_path.exists() else 0
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Wanda-CrystaLLM/1.0",
            "Accept": "*/*",
        }
        if existing_size > 0:
            headers["Range"] = f"bytes={existing_size}-"
        try:
            print(
                f"[download attempt {attempt}/{retries}] {dest.name} "
                f"(resuming from {existing_size / 1e6:.1f} MB)" if existing_size else f"[download] {dest.name}",
                flush=True,
            )
            with requests.get(url, stream=True, timeout=(30, 120), headers=headers, allow_redirects=True) as resp:
                if resp.status_code == 416:
                    # Already fully downloaded
                    tmp_path.replace(dest)
                    return
                resp.raise_for_status()
                is_partial = resp.status_code == 206
                mode = "ab" if (existing_size > 0 and is_partial) else "wb"
                if mode == "wb":
                    existing_size = 0
                content_len = int(resp.headers.get("content-length", 0))
                total = existing_size + content_len if content_len > 0 else 0
                downloaded = existing_size
                last_log = time.time()
                with open(tmp_path, mode) as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            now = time.time()
                            if now - last_log >= 10.0:
                                pct = (100.0 * downloaded / total) if total > 0 else 0.0
                                print(
                                    f"  {dest.name}: {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.1f}%)",
                                    flush=True,
                                )
                                last_log = now
                if total > 0 and downloaded < total:
                    raise IOError(f"Incomplete download: {downloaded}/{total} bytes")
            tmp_path.replace(dest)
            print(f"[done] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
            return
        except Exception as exc:
            print(f"[warn] {dest.name} attempt {attempt} failed: {exc}", flush=True)
            if attempt == retries:
                raise
            time.sleep(min(5 * attempt, 30))


def extract_if_needed(archive: Path, kind: str, data_dir: Path) -> None:
    if kind != "tar":
        return
    target_dir = data_dir / archive.name.replace(".tar.gz", "")
    if (target_dir / "ckpt.pt").exists():
        print(f"[skip] {target_dir} already extracted", flush=True)
        return
    print(f"[extract] {archive.name} -> {data_dir}", flush=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=data_dir)
    print(f"[extracted] {target_dir / 'ckpt.pt'} exists={(target_dir / 'ckpt.pt').exists()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CrystaLLM-Large + train/val CIF archives.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of asset filenames.")
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    for fname, kind in ASSETS:
        if args.only and fname not in args.only:
            continue
        dest = args.data_dir / fname
        download_file(f"{ZENODO_BASE}/{fname}?download=1", dest, force=args.force)
        extract_if_needed(dest, kind, args.data_dir)

    print("All requested assets ready in:", args.data_dir, flush=True)


if __name__ == "__main__":
    main()
