"""Shared SHA-256 manifest and path constants for rl-unified-02 deep-audit v2."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

AUDIT_DIR = Path(__file__).resolve().parent
UNIFIED_DIR = AUDIT_DIR.parent
ROOT = UNIFIED_DIR.parents[2]
GATE1_DIR = ROOT / "outputs/act/cotrain-gate-01"
GATE2_DIR = ROOT / "outputs/act/cotrain-gate-02"
JAW_EXP = ROOT / "outputs/act/jaw-causality-01"
GRASP_DIR = ROOT / "outputs/act/grasp-root-cause-01"
SHADOW_DIR = ROOT / "outputs/act/live-shadow-audit-01"

BASE_MODEL_DIR = GATE2_DIR / "fits/sim-mj-r18pt-30k-wb/checkpoints/030000/pretrained_model"
V5_S43_FINAL = UNIFIED_DIR / "runs/unified-v5-s43/final_actor.pt"
V4_S42_FINAL = UNIFIED_DIR / "runs/unified-v4-s42/final_actor.pt"
INIT_ACTOR_CTRL = UNIFIED_DIR / "init_actor_control.pt"
OPTICS_JSON = ROOT / "assets/calibration/act_camera_optics.json"

USD_ASSETS = {
    "xarm7_gripper.usd": ROOT / "assets/usd/xarm7_gripper.usd",
    "xarm7-offline.usda": JAW_EXP / "xarm7-offline.usda",
    "paper_cube.usd": ROOT / "assets/usd/paper_cube.usd",
    "food_bowl.usd": ROOT / "assets/usd/food_bowl.usd",
    "lab_bench.usd": ROOT / "assets/usd/lab_bench.usd",
    "lab_lights.usd": ROOT / "assets/usd/lab_lights.usd",
    "lab_scene.usd": ROOT / "assets/usd/lab_scene.usd",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_record(path: Path) -> dict:
    rel = str(path.relative_to(ROOT)).replace("\\", "/") if path.is_relative_to(ROOT) else str(path)
    if not path.exists():
        return {"path": rel, "exists": False, "bytes": None, "sha256": None}
    return {
        "path": rel,
        "exists": True,
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def build_sha256_manifest() -> dict:
    r18_files = {}
    if BASE_MODEL_DIR.exists():
        for p in sorted(BASE_MODEL_DIR.iterdir()):
            if p.is_file():
                r18_files[p.name] = file_record(p)

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoints": {
            "v5-s43-final": file_record(V5_S43_FINAL),
            "v4-s42-final": file_record(V4_S42_FINAL),
            "init_actor_control": file_record(INIT_ACTOR_CTRL),
            "r18pt-30k_pretrained_model": r18_files,
        },
        "usd_assets": {name: file_record(path) for name, path in USD_ASSETS.items()},
        "camera_optics": {
            "act_camera_optics.json": file_record(OPTICS_JSON),
        },
    }
    return manifest


def write_sha256_manifest(out_path: Path | None = None) -> dict:
    manifest = build_sha256_manifest()
    target = out_path if out_path is not None else (AUDIT_DIR / "v2_sha256_manifest.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = write_sha256_manifest()
    print(f"Wrote SHA-256 manifest -> {AUDIT_DIR / 'v2_sha256_manifest.json'}")
    print(json.dumps({
        "v5-s43-final": m["checkpoints"]["v5-s43-final"]["sha256"][:16],
        "v4-s42-final": m["checkpoints"]["v4-s42-final"]["sha256"][:16],
        "r18pt-30k_model": m["checkpoints"]["r18pt-30k_pretrained_model"]["model.safetensors"]["sha256"][:16],
        "optics": m["camera_optics"]["act_camera_optics.json"]["sha256"][:16],
        "n_usd_assets": len(m["usd_assets"]),
    }, indent=2))
