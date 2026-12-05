"""Read/write deterministic evidence and verify the prospective release."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes((json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode())


def digest(path):
    path = Path(path)
    data = path.read_bytes()
    if path.suffix in (".py",".json",".lean",".md"):
        data = data.replace(b"\r\n",b"\n")
    return hashlib.sha256(data).hexdigest()


def check_release():
    release = read(HERE/"release.json")
    amendment = read(HERE/"registration/simulation_scope.json")
    original = HERE/"registration/initial_model_spec.json"
    active = HERE/"models/spec.json"
    original_values = read(original)
    original_values.pop(amendment["retired_section"])
    if (original_values != read(active) or digest(active) != amendment["active_model_spec_sha256"]
            or digest(HERE/"release.json") != amendment["original_release_sha256"]):
        raise ValueError("simulation-only amendment changed an accepted endpoint or design")
    for name, sha in release["locked"].items():
        # Historical tests cite the initial seal. Validate it as published and
        # separately validate the simulation-only projection used by current runs.
        path = original if name == "proof/phase3/models/spec.json" else ROOT/name
        if digest(path) != sha:
            raise ValueError(f"preconfirmation contract changed: {name}")
    return digest(HERE/"release.json")
