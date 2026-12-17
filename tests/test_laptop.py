"""Exercise the public, CPU-testable parts of the laptop runner."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
import numpy as np
from ora_lite.laptop import report
from ora_mlx.run import observations, infer


class LaptopTests(unittest.TestCase):
    def test_archived_numbers(self):
        path = Path(__file__).resolve().parents[1] / "docs/laptop.json"
        actual = report()
        self.assertEqual(actual, json.loads(path.read_text()))
        self.assertEqual((actual["n"], actual["within_period"]), (306, 306))
        self.assertEqual((actual["median_ms"], actual["p95_ms"]), (10.6682, 19.2443))

    def test_shapes_and_nonfinite_state(self):
        rgb, state = observations(None)
        with TemporaryDirectory() as d:
            path = Path(d) / "test.npz"
            np.savez(path, rgb=rgb, state=state)
            self.assertEqual(observations(path)[0].shape, (1, 3, 216, 384, 3))
            np.savez(path, rgb=rgb[:, :2], state=state)
            with self.assertRaises(ValueError):
                observations(path)
            state[0, 0] = np.nan
            np.savez(path, rgb=rgb, state=state)
            with self.assertRaises(ValueError):
                observations(path)

    def test_replan_on_same_frame_then_stop(self):
        rgb, state = observations(None)
        s = Mock()
        s.turn.side_effect = [
            {"route": "text"},
            {"route": "action", "block": [[0] * 20] * 5},
            {"route": "done"},
        ]
        rows = list(infer(s, np.repeat(rgb, 3, 0), np.repeat(state, 3, 0), "task", 4))
        self.assertEqual([r["route"] for r in rows], ["action", "done"])
        self.assertEqual([c.args[2] for c in s.turn.call_args_list], ["task", "", ""])
        self.assertIs(s.turn.call_args_list[0].args[0], s.turn.call_args_list[1].args[0])
        self.assertEqual(len(rows[0]["turns"][-1]["block"]), 5)

    def test_plan_limit(self):
        s = Mock()
        s.turn.return_value = {"route": "text"}
        row = list(infer(s, *observations(None), "task", 2))[0]
        self.assertEqual(row["route"], "turn_limit")
        self.assertEqual(s.turn.call_count, 2)
