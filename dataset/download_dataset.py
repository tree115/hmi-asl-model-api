import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import pathlib
import shutil
import tarfile

import requests

base = "https://signdata.cc.gatech.edu/data"
dataset, category = "popsign_v1_0", "game"
output_dir = pathlib.Path(__file__).resolve().parent / "popsign"
DEFAULT_SIGNS = ["hello", "thankyou", "finish", "book"]
DEFAULT_SPLITS = ["train"]
VIDEO_LIMIT = 25  # Maximum videos per sign and split. Use None for all.


def _signer_from_member(member_name):
    stem = pathlib.PurePosixPath(member_name).stem
    signer, sep, _ = stem.partition("-")
    return signer if sep and signer else stem


def _existing_clip_names(sign):
    meta_path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "testing"
        / f"{sign}_test"
        / f"popsign_{sign}_landmarks.json"
    )
    if not meta_path.is_file():
        return set()
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {pathlib.PureWindowsPath(c["video"]).name for c in meta.get("clips", []) if c.get("video")}
    except Exception:
        return set()


def download_videos(url, out, limit=None, max_per_signer=None, skip_names=(), sign_label=""):
    """Stream an archive and save up to limit MP4 files."""
    out = out.resolve()
    skip = set(skip_names)
    signer_counts = Counter()
    count = 0
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        response.raw.decode_content = True
        with tarfile.open(fileobj=response.raw, mode="r|*") as archive:
            for member in archive:
                if (
                    not member.isfile()
                    or pathlib.PurePosixPath(member.name).suffix.lower() != ".mp4"
                ):
                    continue

                filename = pathlib.PurePosixPath(member.name).name
                if filename in skip:
                    continue
                signer = _signer_from_member(member.name)
                if max_per_signer is not None and signer_counts[signer] >= max_per_signer:
                    continue

                destination = (out / member.name).resolve()
                if not destination.is_relative_to(out):
                    raise ValueError(f"Invalid path in archive: {member.name}")

                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.is_file() or destination.stat().st_size == 0:
                    with archive.extractfile(member) as source, destination.open(
                        "wb"
                    ) as target:
                        shutil.copyfileobj(source, target)

                signer_counts[signer] += 1
                skip.add(filename)
                count += 1
                if count % 5 == 0 or count == limit:
                    print(f"  [{sign_label}] {count}/{limit} {filename} (signers={len(signer_counts)})", flush=True)
                if count == limit:
                    break
    return count


def _download_sign(sign, splits, limit, max_per_signer):
    total = 0
    skip = _existing_clip_names(sign)
    for split in splits:
        out = output_dir / dataset / category / split
        url = f"{base}/{dataset}/{category}/{split}/{sign}.tar"
        print(f"Downloading {sign} - {split} (limit={limit}, max_per_signer={max_per_signer})", flush=True)
        count = download_videos(
            url, out, limit, max_per_signer=max_per_signer, skip_names=skip, sign_label=f"{sign}:{split}"
        )
        print(f"Saved {count} videos for {sign} - {split}", flush=True)
        total += count
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--signs", nargs="+", default=DEFAULT_SIGNS)
    parser.add_argument("--splits", nargs="+", default=DEFAULT_SPLITS)
    parser.add_argument(
        "--limit",
        type=int,
        default=VIDEO_LIMIT,
        help="Maximum number of videos per sign and split (default: %(default)s)",
    )
    parser.add_argument(
        "--max-per-signer",
        type=int,
        default=4,
        help="Maximum videos per signer per split (default: %(default)s)",
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    with ThreadPoolExecutor(max_workers=min(args.workers, len(args.signs))) as pool:
        futures = [
            pool.submit(_download_sign, sign, args.splits, args.limit, args.max_per_signer)
            for sign in args.signs
        ]
        for fut in futures:
            fut.result()


if __name__ == "__main__":
    main()
