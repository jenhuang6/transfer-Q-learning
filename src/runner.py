"""Stage frozen modules in an isolated directory. Training requires explicit opt-in."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
KINDS = {"inventory_management": "m5", "battery_control": "city"}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
        return h.hexdigest()


def stage(name, work):
    """Restore the flat import layout and original filenames used by the CPU engines."""
    exp = ROOT / "experiments" / name
    work.mkdir(exist_ok=True, parents=True)
    engine = SOURCE / ("simulation" if name == "simulation" else "applications")
    shutil.copyfile(SOURCE / "dqn.py", work / "_network.py")
    for f in engine.glob("*.py"):
        shutil.copyfile(f, work / ("run.py" if f.name == "training.py" else f.name))
    if name == "simulation":
        for part in ("audit", "configs"):
            shutil.copytree(exp / part, work / part, dirs_exist_ok=True)
        for f in ("data.py", "environment.py", "mdp_utils.py", "randomization.py", "PROTOCOL.md"):
            shutil.copyfile(exp / f, work / f)
        frozen = read(work / "configs/FROZEN.json")
        for group in ("training_code", "config_hashes"):
            for file, expected in frozen[group].items():
                if digest(work / file) != expected:
                    raise ValueError(f"Frozen simulation file changed: {file}")
        return
    kind = KINDS[name]
    for sub in ("configs", "adapters", "checkpoints", "datasets", "results"):
        (work / sub).mkdir(exist_ok=True)
    adapter = "city" if kind == "city" else "inventory"
    (work / "adapters/__init__.py").touch()
    shutil.copyfile(exp / "environment.py", work / "adapters" / (adapter + ".py"))
    shutil.copyfile(engine / "protocol.json", work / "configs/protocol.json")
    protocol = read(engine / "protocol.json")
    targets = protocol[kind]["targets"]
    (work / "configs/targets.json").write_text(json.dumps({kind: targets}))
    for target in targets:
        folder = f"{kind}_{target}"
        shutil.copytree(exp / "configs" / folder, work / "experiments" / folder, dirs_exist_ok=True)


def call(work, *args):
    subprocess.run([sys.executable, "-B", *args], cwd=work, check=True)


def main(name):
    parser = argparse.ArgumentParser(description=f"Frozen {name.replace('_', ' ')} experiment")
    parser.add_argument("--train", action="store_true", help="Fit all four methods and evaluate them.")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    args = parser.parse_args()
    if not args.train:
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            stage(name, work)
            if name == "simulation":
                call(work, "-c", "import run, summarize; run.frozen(); assert len(run.cells()) == 240")
            else:
                call(work, "execute.py", KINDS[name], "--check")
        print(f"{name}: imports and frozen configuration OK. No data collection or training.")
        return

    if not __debug__:
        raise SystemExit("Run Python without -O. The training code uses assertions.")
    if name != "simulation":
        raw = ROOT / "data/raw"
        for file, expected in read(ROOT / "data/inputs.json")[KINDS[name]].items():
            if not (raw / file).is_file() or digest(raw / file) != expected:
                raise SystemExit(f"Missing or changed input: {file}. See data/README.md.")
    work = ROOT / "runs" / name
    stage(name, work)
    if name == "simulation":
        call(work, "run.py", "--phase", "formal", "--workers", str(args.workers))
        call(work, "summarize.py")
    else:
        call(work, "execute.py", KINDS[name], str(args.workers))
        call(work, "analyze.py", KINDS[name])
