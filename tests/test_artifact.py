import unittest
from itertools import product
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch
from pathlib import Path
import subprocess
import sys
import numpy as np
from docqa.memory import Backing, Exhausted
from docqa.numeric import execute_financial_program
from docqa.ensemble import early_exit
from docqa.reuse import VisionReuse
from docqa import replay


class Tests(unittest.TestCase):
    def test_vote(self):
        for a, b, c in product(range(3), repeat=3):
            last = Mock(return_value=c)
            i, n = early_exit(a, b, last)
            self.assertEqual((a, b, c)[i], b if b == c else a)
            self.assertEqual(n, 2 + int(a != b))
            self.assertEqual(last.call_count, n - 2)
        self.assertAlmostEqual(replay.votes()["tatdqa"]["forwards"], 2.18598, 5)

    def test_arithmetic(self):
        self.assertEqual(
            execute_financial_program("(100-80)/80", "percent")["answer"], 25
        )
        with self.assertRaises(ValueError):
            execute_financial_program("open(0)", "none")
        with self.assertRaises(ZeroDivisionError):
            execute_financial_program("1/0", "none")

    def test_slab(self):
        pool = Backing(1536)
        a, b, c = [pool.reserve(7)[1] for _ in range(3)]
        pool.release(a)
        pool.release(c)
        with self.assertRaises(Exhausted):
            pool.reserve(600)
        pool.release(b)
        self.assertEqual(pool.verify()["free_extents"], 1)
        _, new = pool.reserve(7)
        with self.assertRaises(RuntimeError):
            pool.release(a)
        pool.release(new)
        self.assertEqual(pool.verify()["live_charged_bytes"], 0)

    def test_key_and_wrapper(self):
        visual = Obj(
            training=False,
            forward=Mock(
                side_effect=lambda *a, **k: Obj(
                    last_hidden_state=np.zeros(2),
                    pooler_output=np.zeros(2),
                    deepstack_features=[],
                )
            ),
        )
        cache = VisionReuse(Obj(model=Obj(visual=visual)), True, "weights")

        def call(identity="bytes", cap=192):
            with cache.bind(identity, cap):
                return visual.forward(
                    Obj(device="cpu", dtype="float"), grid_thw=np.array([[1, 4, 4]])
                )

        call().pooler_output = None
        self.assertIsNotNone(call().pooler_output)
        call("changed")
        call("changed", 160)
        cache.checkpoint_hash = "other"
        call("changed", 160)
        self.assertEqual((cache.hits, cache.misses), (1, 4))

    def test_receipts(self):
        r = replay.receipts()
        self.assertFalse(r["SROIE 1280"]["passes"])
        self.assertAlmostEqual(r["SROIE 1536"]["lower0125"], -0.00977, 5)

    def test_service(self):
        r = replay.fixed()
        self.assertAlmostEqual(r[960]["delta"], -0.03177, 5)
        n = replay.natural()[640]
        self.assertGreater(n["packed"]["lanes"], n["raw"]["lanes"])
        self.assertLess(n["packed"]["correct"], n["raw"]["correct"])

    def test_bad_plan(self):
        load = replay.load
        with patch.object(
            replay,
            "load",
            side_effect=lambda k: dict(load(k), traces=1) if k == "plan" else load(k),
        ):
            with self.assertRaises(ValueError):
                replay.fixed()

    def test_request_pairs(self):
        for name, n in [("slides", 116), ("pdf", 108), ("model", 108)]:
            self.assertEqual(replay.document(name)["matched"], n)
        self.assertAlmostEqual(replay.context()["peak_mib"], 3010.2, 1)

    def test_cli(self):
        subprocess.run([sys.executable, "-m", "docqa", "verify"], check=True)

    def test_figures(self):
        figures = list(Path("figures").glob("*.svg"))
        self.assertEqual(len(figures), 23)
        for f in figures:
            s = f.read_text(encoding="utf8")
            self.assertIn("<text", s)
            self.assertNotIn("<image", s)
