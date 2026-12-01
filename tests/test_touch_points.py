import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import FakeRobot  # noqa: E402
from scripts.touch_points import derive, main, record  # noqa: E402


def test_record_follows_labels_skips_and_extra_labels():
    r = FakeRobot(verbose=False).connect()
    answers = iter(["", "s", "mug", "", "q"])
    pts = record(r, ["table", "edge_front", "cube_mark", "target_mark"], ask=lambda _: next(answers), log=lambda *_: None)
    assert set(pts) == {"table", "mug", "cube_mark"}        # edge_front skipped, mug added, cube_mark re-asked, q before target


def test_derive_table_and_marks():
    pts = {"table": [[0.5, 0.0, 0.001], [0.3, 0.2, 0.003], [0.6, -0.2, -0.001]],
           "edge_front": [[0.90, 0.0, 0.0]], "edge_back": [[-0.30, 0.0, 0.0]],
           "edge_left": [[0.3, 0.60, 0.0]], "edge_right": [[0.3, -0.60, 0.0]],
           "cube_mark": [[0.55, 0.10, 0.0]], "mug": [[0.6, 0.3, 0.0]]}
    d = derive(pts)
    assert d["table_z"] == 0.001 and d["table_z_spread_mm"] == 4.0
    assert d["table_x"] == [-0.3, 0.9] and d["table_y"] == [-0.6, 0.6]
    assert d["cube_mark"] == [0.55, 0.1, 0.0] and d["mug"] == [0.6, 0.3, 0.0]


def test_cli_fake_writes_json(tmp_path, monkeypatch):
    out = tmp_path / "pts.json"
    monkeypatch.setattr("builtins.input", lambda _: "q")
    assert main(["--fake", "--out", str(out)]) == 0
    assert json.load(open(out))["source"] == "fake"
