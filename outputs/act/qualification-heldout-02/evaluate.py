"""Score the 5000-step / batch-8 retrain on the same held-out episodes (009, 010), with the exact scoring code of
qualification-heldout-01/run.py, so the numbers compare one-to-one with its evaluation.json. Offline.
  .venv/Scripts/python.exe evaluate.py"""
import importlib.util
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("run01", OUT.parent / "qualification-heldout-01/run.py")
run01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run01)

inputs = run01.read_json(run01.PILOT / "inputs.json")
scores = {}
for step in (1000, 2000, 3000, 4000, 5000):
    policy = run01.Policy(OUT / f"fit/checkpoints/{step:06d}/pretrained_model", "cuda")
    scores[str(step)] = {inputs[i]["source_trial"]: run01.evaluate(policy, run01.RawEpisode(inputs[i]["episode"]))
                         for i in run01.TEST_IDS}
    del policy
    s = scores[str(step)]["qualification-009"]["all"]
    print(step, {k: round(v, 4) for k, v in s.items()}, flush=True)
(OUT / "evaluation.json").write_text(json.dumps({"stride": run01.REPLAN_STEPS, "training": "steps 5000, batch 8, else identical to qualification-heldout-01",
    "scope": "Recorded inputs, no actuation. Estimated held-out jaw labels.", "checkpoints": scores}, indent=2))
