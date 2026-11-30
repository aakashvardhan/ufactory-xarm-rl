import copy
from dataclasses import replace

import numpy as np
import pytest

from calibration_fixtures import CONTROLLER, EXISTING, K, perturb, synthetic_landmarks, synthetic_plane_views
from xarm_twin.act_data import ACT_CAMERA_CALIBRATION, ACT_CAMERA_OPTICS, validate_optics
from xarm_twin.plane_report import check_render, evaluate_plane_fit, load_landmarks
from xarm_twin.wrist_calibration import bench_from_base_lab, bench_from_gripper

STAMP = "2026-12-01T00:00:00+00:00"


def evaluate(train_truth, held_truth):
    train = synthetic_plane_views(train_truth, normal_noise_deg=0.05, distance_noise_mm=0.5)[:10]
    held = synthetic_plane_views(held_truth)[10:]
    marks = {**synthetic_landmarks(train, train_truth, bench_from_base_lab()),
             **synthetic_landmarks(held, held_truth, bench_from_base_lab(), seed=3)}
    return evaluate_plane_fit(train, held, EXISTING, ACT_CAMERA_OPTICS, CONTROLLER, STAMP, landmarks=marks)


def test_selection_adopts_a_mount_that_improves_the_heldout_poses():
    truth = perturb(EXISTING, mm=8, deg=3)
    report, candidate = evaluate(truth, truth)
    plane, pixels = report["heldout_plane_pooled"], report["heldout_px_pooled"]
    assert report["selected"] == "fitted" and report["meets_5px_target"]
    assert plane["fitted"]["median_angle_deg"] < plane["existing"]["median_angle_deg"]
    assert pixels["fitted_lab_base"]["median_px"] < pixels["existing"]["median_px"]
    assert abs(report["base_in_plane"]["dx_mm"]) < 1.0
    fit_block = report["plane_fit"]
    assert fit_block["lean_spread_deg"] > 3 and fit_block["translation_sigma_mm"] < 5 and fit_block["offset_sigma_mm"] < 5
    for key in ("lean_spread_deg", "translation_sigma_mm", "offset_sigma_mm"):
        assert candidate["gripper_cam"]["fit"][key] == fit_block[key]
    validate_optics(candidate)
    fitted = np.asarray(candidate["gripper_cam"]["color_to_gripper_opencv"])
    np.testing.assert_allclose(bench_from_gripper(candidate["studio_pose"]["tcp_mm_deg"], CONTROLLER) @ fitted,
                               candidate["gripper_cam"]["color_to_bench_opencv"], atol=1e-9)
    assert candidate["captured_at_utc"] == STAMP
    np.testing.assert_array_equal(ACT_CAMERA_OPTICS["gripper_cam"]["color_to_gripper_opencv"], EXISTING)


def test_selection_keeps_the_existing_mount_when_only_training_improves():
    report, candidate = evaluate(perturb(EXISTING, mm=8, deg=3), EXISTING)
    assert report["selected"] == "existing" and candidate is None


def test_selection_keeps_the_existing_mount_when_heldout_pixels_veto_a_better_plane():
    truth = perturb(EXISTING, mm=8, deg=3)
    train = synthetic_plane_views(truth, normal_noise_deg=0.05, distance_noise_mm=0.5)[:10]
    held = synthetic_plane_views(truth)[10:]  # the held-out planes favour the fitted mount ...
    marks = {**synthetic_landmarks(train, truth, bench_from_base_lab()),
             **synthetic_landmarks(held, EXISTING, bench_from_base_lab(), seed=3)}  # ... the pixels the existing one
    report, candidate = evaluate_plane_fit(train, held, EXISTING, ACT_CAMERA_OPTICS, CONTROLLER, STAMP, landmarks=marks)
    plane, pixels = report["heldout_plane_pooled"], report["heldout_px_pooled"]
    assert plane["fitted"]["median_angle_deg"] < plane["existing"]["median_angle_deg"]
    assert plane["fitted"]["median_abs_distance_mm"] < plane["existing"]["median_abs_distance_mm"]
    assert pixels["fitted_lab_base"]["median_px"] > pixels["existing"]["median_px"]
    assert report["selected"] == "existing" and candidate is None


def test_heldout_views_without_a_plane_are_reported_and_all_missing_is_refused():
    truth = perturb(EXISTING, mm=8, deg=3)
    train = synthetic_plane_views(truth, normal_noise_deg=0.05, distance_noise_mm=0.5)[:10]
    held = synthetic_plane_views(truth)[10:]
    missing = replace(held[0], normal_camera=None, distance_m=None)
    report, _ = evaluate_plane_fit(train, [missing, held[1]], EXISTING, ACT_CAMERA_OPTICS, CONTROLLER, STAMP)
    assert report["heldout_plane"][missing.name] == {"status": "unavailable"}
    assert report["heldout_px"] == {} and report["meets_5px_target"] is None
    with pytest.raises(ValueError, match="held-out"):
        evaluate_plane_fit(train, [missing], EXISTING, ACT_CAMERA_OPTICS, CONTROLLER, STAMP)


def test_render_must_match_its_capture_and_the_current_calibration():
    sample = {"joints_deg": [1.0] * 7, "tcp_mm_deg": [0.0] * 6}
    audit = {"studio_sample": sample, "act_camera_calibration": ACT_CAMERA_CALIBRATION,
             "color_to_gripper_opencv": EXISTING.tolist(),
             "simulated_cameras": {"gripper_cam": {"intrinsics_px": K.tolist()}}}
    check_render(audit, sample)
    with pytest.raises(ValueError, match="rerender"):
        check_render({k: v for k, v in audit.items() if k != "act_camera_calibration"}, sample)
    with pytest.raises(ValueError, match="rerender"):
        check_render({**audit, "color_to_gripper_opencv": perturb(EXISTING, 5, 0).tolist()}, sample)
    with pytest.raises(ValueError, match="different capture"):
        check_render(audit, {**sample, "joints_deg": [2.0] * 7})


def test_landmark_csv_keeps_only_verified_matches(tmp_path):
    path = tmp_path / "calibrated_overhead_rgbd-landmarks.csv"
    path.write_text("bench_x_m,bench_y_m,observed_x_px,observed_y_px,sim_x_px,sim_y_px,studio_x_px,studio_y_px,"
                    "heldout,inlier,homography_error_px\n"
                    "0.4,0.1,100,200,0,0,0,0,False,True,0.5\n"
                    "0.5,0.2,300,250,0,0,0,0,True,False,9.0\n", encoding="utf-8")
    marks = load_landmarks(path)
    np.testing.assert_allclose(marks.bench_xy, [[0.4, 0.1]])
    np.testing.assert_allclose(marks.px, [[100, 200]])


def test_optics_validation_rejects_a_wrong_serial():
    bad = copy.deepcopy(ACT_CAMERA_OPTICS)
    bad["gripper_cam"]["serial"] = "000000000000"
    with pytest.raises(ValueError, match="gripper_cam"):
        validate_optics(bad)
