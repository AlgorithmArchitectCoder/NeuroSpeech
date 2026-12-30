"""Run with python -m unittest discover -s tests -v from the repository root."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from neurospeech import FS
from neurospeech.analysis import decode, evaluate, folds, permutations, projection, write_results
from neurospeech.features import bandpower
from neurospeech.report import render
from neurospeech.source import check


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load("study/pilot.npz", allow_pickle=False) as f:
            cls.d = dict(f)
        cls.results = evaluate(cls.d)

    def test_trial_integrity(self):
        d = self.d
        self.assertEqual(d["eeg"].shape, (200, 512))
        self.assertEqual(d["peripheral"].shape, (200, 12))
        self.assertEqual(d["traces"].shape, (200, 11, 576))
        self.assertEqual(len(np.unique(d["eeg"], axis=0)), 200)
        for prefix in ("", "visual_"):
            y, s, t = (d[prefix + k] for k in ("y", "session", "trial"))
            self.assertEqual(len(set(zip(s, t))), 200)
            for sid, count in enumerate([20,20,10], 1):
                np.testing.assert_array_equal(np.bincount(y[s==sid]), [count]*4)
        self.assertFalse(set(zip(d["session"],d["trial"])) &
                         set(zip(d["visual_session"],d["visual_trial"])))

    def test_no_leakage(self):
        s = self.d["session"]
        seen = np.zeros(len(s))
        for train, test in folds(s):
            self.assertFalse(set(s[train]) & set(s[test]))
            seen[test] += 1
        np.testing.assert_array_equal(seen, np.ones(len(s)))
        # Changing other test observations must not alter the first prediction.
        x = self.d["eeg"]
        h = projection(x[:160], x[160:])
        np.testing.assert_allclose(h[:1], projection(x[:160], x[160:161]), atol=1e-10)

    def test_block_shuffles(self):
        run, y = self.d["run"], self.d["y"]
        lab = permutations(y, run, 25, seed=42)
        np.testing.assert_array_equal(lab[0],y)
        self.assertFalse(np.array_equal(lab[1],y))
        for group in np.unique(run):
            idx = run == group
            for draw in lab[1:]:
                np.testing.assert_array_equal(np.sort(draw[idx]), np.sort(y[idx]))

    def test_projection_matches_explicit_primal_fit(self):
        rng = np.random.default_rng(804)
        x = rng.normal(size=(50, 9))
        y = np.eye(4)[np.arange(40) % 4]
        z = (x-x[:40].mean(0))/x[:40].std(0)
        a, b = z[:40], z[40:]
        w = np.linalg.solve(a.T @ a + 9*np.eye(9), a.T @ (y-y.mean(0)))
        np.testing.assert_allclose(projection(x[:40],x[40:]) @ y, b @ w + y.mean(0), atol=1e-10)

    def test_spectral_bands_and_time_boundaries(self):
        t = np.arange(1153)/FS
        x = np.sin(2*np.pi*np.array([6,10,20,35])[:,None]*t)[None,:,:]
        expected = bandpower(x)
        np.testing.assert_array_equal(expected.reshape(4,4).argmax(1),np.arange(4))
        x[...,:384] = 1000
        x[...,896:] = -1000
        np.testing.assert_array_equal(bandpower(x),expected)

    def test_positive_control_and_bad_groups(self):
        y = np.tile(np.arange(4), 24)
        s = np.repeat([1,2,3],32)
        x = np.eye(4)[y]
        r = decode(x,y,s,s,n=99)
        self.assertEqual(r["balanced_accuracy"], 1)
        self.assertEqual(r["p"], .01)
        with self.assertRaises(ValueError):
            decode(x,y,s,np.zeros_like(s))
        with self.assertRaises(ValueError):
            decode(x,y,s*0,s)

    def test_invalid_file_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"tiny"
            path.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                check(path, {"sha256":"0"*64, "size":5})

    def test_reproduce_study(self):
        saved = json.loads(Path("study/metrics.json").read_text())
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            write_results(self.results, dest)
            self.assertEqual(json.loads((dest/"metrics.json").read_text()), saved)
            with (dest/"predictions.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 600)
            render(self.d,self.results,dest/"report.html")
            html = (dest/"report.html").read_text(encoding="utf-8")
            self.assertNotIn("/* DATA */",html)
            self.assertNotIn("<script src=",html)
            self.assertIn("Trial explorer",html)

    def test_totals_and_null_tail(self):
        for r in self.results.values():
            np.testing.assert_array_equal(np.argmax(r["scores"],axis=1), r["predicted"])
            self.assertEqual(np.trace(r["matrix"]), r["correct"])
            self.assertEqual(r["p"], (1+sum(v >= r["balanced_accuracy"] for v in r["null"]))/1000)
            self.assertEqual(r["total"],sum(f["total"] for f in r["folds"]))


if __name__ == "__main__":
    unittest.main()
