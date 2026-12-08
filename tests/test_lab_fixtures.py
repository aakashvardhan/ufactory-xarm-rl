"""Cube A and bowl B resting positions: camera-measured fixtures override the 2026-11-12 overhead scan.

The scan put A 163 mm from where every demonstration grasped it (outputs/act/lift-diagnosis-01). The fixture file
holds positions measured from the demonstrations' own wrist-camera frames (outputs/act/fixture-from-cameras-01).
"""
import json
import os

from xarm_twin import lab

SCAN = {"object_xy_m": {"cube": [0.107, 0.244], "bowl": [0.102, -0.081]}}
FIXTURES = {"cube_xy_m": [0.085, 0.085], "bowl_xy_m": [0.085, -0.072]}


def test_fixture_positions_replace_the_scan():
    cube, bowl = lab.resting_positions(SCAN, FIXTURES)
    assert cube == (0.085, 0.085, lab.CUBE_EDGE / 2)
    assert bowl == (0.085, -0.072, 0.0)


def test_without_fixtures_the_scan_positions_are_kept():
    cube, bowl = lab.resting_positions(SCAN, None)
    assert cube == (0.107, 0.244, lab.CUBE_EDGE / 2)
    assert bowl == (0.102, -0.081, 0.0)


def test_the_scene_uses_the_repo_fixture_file():
    path = os.path.join(lab.ROOT, "assets", "calibration", "fixture_positions.json")
    with open(path, encoding="utf-8") as f:
        fixtures = json.load(f)
    assert fixtures["source"] and fixtures["method"]  # provenance travels with the numbers
    assert lab.CUBE_POS == (*fixtures["cube_xy_m"], lab.CUBE_EDGE / 2)
    assert lab.BOWL_POS == (*fixtures["bowl_xy_m"], 0.0)
