"""Run scripts/lab_place_expert.py --policy unchanged, except cube A starts at the demonstrated grasp spot.
Patches xarm_twin.lab.CUBE_POS before the task config is imported. Same checkpoint, start pose, cameras.
  C:/IsaacLab3/.venv/Scripts/python.exe policy_cube_at_grasp.py <lab_place_expert args...>"""
import runpy, sys
REPO = r"C:\Users\GUA-ADMIN\Desktop\Aakash\ufactory-xarm-rl"
sys.path.insert(0, REPO)
from xarm_twin import lab
lab.CUBE_POS = (0.11438, 0.08146, lab.CUBE_EDGE / 2)
print("CUBE_POS override", lab.CUBE_POS, flush=True)
sys.argv = [REPO + r"\scripts\lab_place_expert.py", *sys.argv[1:]]
runpy.run_path(sys.argv[0], run_name="__main__")
