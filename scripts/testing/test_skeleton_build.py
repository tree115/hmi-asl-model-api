"""Test skeleton-build: khung xương trung vị nhiều người, cổ tay ở gốc, đơn vị = lòng bàn tay."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.multisigner_templates import median_skeletons

# Tay mẫu: cổ tay ở gốc, gốc ngón trỏ cách cổ tay 10 đơn vị theo y.
BASE = np.zeros((21, 3))
for i in range(21):
    BASE[i] = (i % 5 * 0.5, (1 + i // 5) * 2.0, 0.01 * i)
BASE[0] = (0.0, 0.0, 0.0)
BASE[9] = (0.0, 10.0, 0.0)


def _samples(signer_offset, jitter):
    rng = np.random.default_rng(7)
    L = np.stack([BASE + signer_offset + rng.normal(0, jitter, (21, 3)) for _ in range(6)])
    return L


class MedianSkeletonsTest(unittest.TestCase):
    def test_wrist_at_origin_and_palm_length_unit(self):
        L = np.concatenate([_samples((0, 0, 0), 0.01), _samples((3, -2, 0.5), 0.01)])
        y = np.array(["A"] * 12)
        s = np.array(["aslhg:P1"] * 6 + ["aslhg:P2"] * 6)
        out = median_skeletons(L, y, s)
        self.assertEqual(list(out), ["A"])
        sk = out["A"]
        self.assertEqual(sk.shape, (21, 3))
        self.assertTrue(np.allclose(sk[0], 0, atol=1e-6))
        self.assertAlmostEqual(float(np.linalg.norm(sk[9, :2])), 1.0, places=4)

    def test_missing_letter_skipped_and_source_without_landmarks_ignored(self):
        L = _samples((0, 0, 0), 0.01)
        y = np.array(["A"] * 6)
        s = np.array(["aslhg:P1"] * 6)
        out = median_skeletons(L, y, s, letters=list("AB"))
        self.assertEqual(list(out), ["A"])


class SkeletonBuildCliTest(unittest.TestCase):
    def test_cli_writes_npz_and_skips_sources_without_landmarks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rng = np.random.default_rng(3)
            L = np.stack([BASE + rng.normal(0, 0.01, (21, 3)) for _ in range(8)])
            y = np.array(["B"] * 8)
            s = np.array(["danras:S1"] * 8)
            with_l = tmp / "withl.features.npz"
            np.savez_compressed(with_l, X=np.zeros((8, 46)), y=y, signer=s,
                                paths=np.array(["p"] * 8), L=L, WH=np.full((8, 2), 100))
            no_l = tmp / "nol.features.npz"
            np.savez_compressed(no_l, X=np.zeros((4, 46)), y=np.array(["B"] * 4),
                                paths=np.array(["p"] * 4))
            out = tmp / "skeletons.npz"
            from scripts.multisigner_templates import main
            main(["skeleton-build", "--inputs", str(with_l), str(no_l), "--out", str(out)])
            d = np.load(out, allow_pickle=False)
            self.assertEqual(list(d["labels"]), ["B"])
            self.assertEqual(d["landmarks"].shape, (1, 21, 3))
            sk = d["landmarks"][0]
            self.assertTrue(np.allclose(sk[0], 0, atol=1e-9))
            self.assertAlmostEqual(float(np.linalg.norm(sk[9, :2])), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
