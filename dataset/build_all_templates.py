"""Build PRETEND and merge it with the existing sign templates.

The script expects the HELLO, THANKYOU, BOOK, and FINISH v2 archives to already
exist. It writes one archive containing all five labels.
"""

import argparse
from pathlib import Path
import sys

import numpy as np

DATASET = Path(__file__).resolve().parent
ROOT = DATASET.parent
sys.path.insert(0, str(ROOT))

from dataset.build_template_metadata import build_label  # noqa: E402
from errors.feature_sample import save_templates  # noqa: E402


DEFAULT_ARCHIVES = {
    "HELLO": ROOT / "testing/hello_test/popsign_hello_template_v2.npz",
    "THANKYOU": ROOT / "testing/thankyou_test/popsign_thankyou_template_v2.npz",
    "BOOK": ROOT / "testing/book_test/popsign_book_template_v2.npz",
    "FINISH": ROOT / "testing/finish_test/popsign_finish_template_v2.npz",
}
DEFAULT_OUTPUT = DATASET / "template_metadata.npz"


def load_template(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.asarray(archive[key]) for key in archive.files}


def merge_templates(template_sets):
    """Merge per-label template dictionaries while preserving shared fields."""
    # Optional v2 fields were not written by every older template build. Keep
    # only fields available in every source so the merged archive is coherent.
    common_keys = set(template_sets[0])
    for template in template_sets[1:]:
        common_keys.intersection_update(template)
    template_sets = [
        {key: value for key, value in template.items() if key in common_keys}
        for template in template_sets
    ]
    merged = {}
    label_count = 0
    for template in template_sets:
        labels = np.asarray(template["labels"])
        current_count = len(labels)
        label_count += current_count
        for key, value in template.items():
            value = np.asarray(value)
            if key not in merged:
                merged[key] = value.copy()
                continue
            previous = merged[key]
            per_label = previous.ndim > 0 and previous.shape[0] == label_count - current_count
            if per_label and value.ndim > 0 and value.shape[0] == current_count:
                merged[key] = np.concatenate((previous, value), axis=0)
            elif not np.array_equal(previous, value):
                raise ValueError(f"Shared template field differs: {key}")
    return merged


def build_pretend():
    videos = sorted((DATASET / "raw/video/pretend").glob("*.mp4"))
    if not videos:
        raise FileNotFoundError("No PRETEND videos found in dataset/raw/video/pretend")
    return build_label("PRETEND", videos)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--hello", type=Path, default=DEFAULT_ARCHIVES["HELLO"])
    parser.add_argument("--thankyou", type=Path, default=DEFAULT_ARCHIVES["THANKYOU"])
    parser.add_argument("--book", type=Path, default=DEFAULT_ARCHIVES["BOOK"])
    parser.add_argument("--finish", type=Path, default=DEFAULT_ARCHIVES["FINISH"])
    args = parser.parse_args()

    existing = [args.hello, args.thankyou, args.book, args.finish]
    missing = [str(path) for path in existing if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing template archive(s): " + ", ".join(missing))

    templates = [load_template(path) for path in existing]
    templates.append(build_pretend())
    save_templates(args.output, merge_templates(templates))
    print(f"Wrote combined archive: {args.output}")


if __name__ == "__main__":
    main()
