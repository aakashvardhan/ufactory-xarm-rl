"""Print clean summary tables from audit_results.json."""
import json
from pathlib import Path

d = json.loads((Path(__file__).resolve().parent / "audit_results.json").read_text(encoding="utf-8"))

print("=== STREAM INTEGRITY ===")
for k, v in d["stream_integrity"].items():
    r = v["camera_registers_before"]["top_cam"]
    print(
        f"{k:18s} | steps={v['n_steps']:3d} | sent={v['bytes_sent']} | "
        f"exp={r['exposure']:.0f} gain={r['gain']:.0f} wb={r['white_balance']:.0f} stable={v['camera_registers_stable']} | "
        f"skew={v['pair_skew_ms']['median']:.2f}/{v['pair_skew_ms']['max']:.2f}ms | "
        f"pkt={v['report_packets']} per={v['report_period_ms']:.3f}ms step_max={v['report_max_step_ms']:.2f}ms "
        f"ok={v['report_sample_times_ok']} gap_max={v['report_max_recv_gap_ms']:.1f}ms | "
        f"obs_age={v['true_obs_age_ms']['combined_median']:.1f}/{v['true_obs_age_ms']['combined_p95']:.1f}ms | "
        f"fk_err={v['urdf_fk_vs_controller_tcp_mm']['mean']:.2f}mm"
    )

print("\n=== OOD DISTANCE ===")
for k, v in d["ood_distance"].items():
    print(
        f"{k:18s} | top_cos={v['top_cam_resnet18_cos_dist']['median']:.4f}/{v['top_cam_resnet18_cos_dist']['max']:.4f} | "
        f"wri_cos={v['gripper_cam_resnet18_cos_dist']['median']:.4f}/{v['gripper_cam_resnet18_cos_dist']['max']:.4f} | "
        f"j_linf={v['joint_linf_deg_to_train']['median']:.2f}/{v['joint_linf_deg_to_train']['max']:.2f}deg"
    )

print("\n=== PROBE 1 DETAILS ===")
p1 = d["probe1_spatial_servoing"]
print("Arm pose constancy max deg:", p1["arm_pose_constancy_max_deg"])
for s, sv in p1["per_seed"].items():
    c = sv["conditions"]["p1_center_v2"]
    print(
        f"Seed {s}: center dTCP_t10={c['delta_tcp_t10_mean_mm']} +/- {c['delta_tcp_t10_std_mm']} mm | "
        f"inf={c['mean_inf_ms']}ms | obs_to_act={c['obs_to_action_age_ms']}ms | sign={sv['sign_agreement_count']}"
    )
    for sh, shv in sv["shifts"].items():
        print(
            f"  {sh:13s}: resp_t10={shv['resp_t10_xyz_mm']} mm | "
            f"gain_t10={shv['directional_gain_t10']:+.4f} | gain_mean={shv['directional_gain_chunk_mean']:+.4f} | "
            f"cross={shv['cross_axis_t10_mm']:+.3f}mm | sign={shv['sign_agreement']}"
        )

print("\n=== PROBE 2 DETAILS ===")
p2 = d["probe2_grasp_counterfactual"]
print("Pose diff L_inf deg:", p2["pose_diff_linf_deg"], "present TCP:", p2["present_tcp_mm"], "absent TCP:", p2["absent_tcp_mm"])
for s, sv in p2["per_seed"].items():
    print(f"Seed {s}: contrasts={sv['contrasts']}")
    for cond in ("p2_cube_present", "p2_cube_absent"):
        for j in ("jaw_0.00", "jaw_0.41"):
            x = sv[cond][j]
            print(
                f"  {cond:16s} {j}: mean={x['pred_jaw_mean']:+.4f} +/- {x['pred_jaw_std']:.4f} "
                f"(max={x['pred_jaw_max']:+.4f}, frac>=0.05={x['frac_steps_ge_0_05']})"
            )

print("\n=== PROBE 3 DETAILS ===")
p3 = d["probe3_descent_shadow"]
ann = p3["blind_annotations"]["p3_cube_present_v3"]
print(
    f"Blind entry: {ann['cube_entry_elapsed_s']}s, bracket={ann['cube_entry_bracket_s']}s, "
    f"Z_bracket={ann['cube_entry_tcp_z_mm_bracket']}mm, monotonic={ann['monotonic']}"
)
for s, sv in p3["per_seed"].items():
    for cond in ("p3_cube_present_v3", "p3_cube_absent"):
        x = sv[cond]
        print(
            f"  Seed {s} {cond:18s}: minZ={x['min_tcp_z_mm']}mm | max_jaw={x['max_pred_jaw_chunk_mean']:+.4f} | "
            f"inf={x['mean_inf_ms']}ms | close_30hz={x['first_sustained_close_30hz_3ticks']} | "
            f"close_3hz={x['first_sustained_close_3hz_3replans']} | delta_vs_entry={x['delta_close_minus_blind_entry_s']}s"
        )

print("\n=== CROSS SEED ===")
print(json.dumps(d["cross_seed_agreement"], indent=2))
