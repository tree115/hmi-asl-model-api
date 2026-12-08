import argparse
import pathlib
import shutil
import tarfile

import requests

base = "https://signdata.cc.gatech.edu/data"
dataset, category = "popsign_v1_0", "game"
output_dir = pathlib.Path(__file__).resolve().parent / "popsign"
signs = ["pretend"]
splits = ["train"]
VIDEO_LIMIT = 30  # Maximum videos per sign and split. Use None for all.


def download_videos(url, out, limit=None):
    """Stream an archive and save up to limit MP4 files."""
    out = out.resolve()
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

                destination = (out / member.name).resolve()
                if not destination.is_relative_to(out):
                    raise ValueError(f"Invalid path in archive: {member.name}")

                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, destination.open(
                    "wb"
                ) as target:
                    shutil.copyfileobj(source, target)

                count += 1
                if count == limit:
                    break
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=VIDEO_LIMIT,
        help="Maximum number of videos per sign and split (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    for sign in signs:
        for split in splits:
            out = output_dir / dataset / category / split
            url = f"{base}/{dataset}/{category}/{split}/{sign}.tar"
            print(f"Đang tải {sign} - {split}")
            count = download_videos(url, out, args.limit)
            print(f"Đã lưu {count} video cho {sign} - {split}")


if __name__ == "__main__":
    main()
