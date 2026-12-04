"""Worker for vetted numerical candidates. Only fitted model bytes cross phases.

The isolated working directory, restricted imports and file audit are guards
against accidental leakage, not a sandbox for adversarial native extensions.
"""

import contextlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import sys
import sysconfig

# Isolated Python excludes the user's site-packages. Restore only the package
# roots that contain the two allowed numerical dependencies, never PYTHONPATH.
NUMERIC_LIBS = [Path(p).resolve() for p in os.environ.pop("RESYMBOL_NUMERIC_LIBS", "").split(os.pathsep) if p]
sys.path.extend(str(p) for p in NUMERIC_LIBS if str(p) not in sys.path)
import numpy as np


def restrict_io(stage):
    libraries = [Path(sysconfig.get_path(key)).resolve()
                 for key in ("stdlib", "platstdlib", "purelib", "platlib")]
    libraries.extend([Path(sys.base_prefix) / "DLLs", Path(sys.base_prefix) / "Library"])
    libraries.extend(NUMERIC_LIBS)

    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            flags = args[2] if isinstance(args[2], int) else 0
            writing = bool(flags & (os.O_CREAT | os.O_WRONLY | os.O_RDWR | os.O_TRUNC))
            allowed = path.is_relative_to(stage) or (
                not writing and any(path.is_relative_to(p) for p in libraries))
            if not allowed:
                raise PermissionError("blind worker cannot open a non-public file")
        if event in ("subprocess.Popen", "os.system", "socket.connect", "os.chdir"):
            raise PermissionError(f"operation unavailable in blind worker: {event}")

    sys.addaudithook(audit)


def load_candidate(stage):
    spec = importlib.util.spec_from_file_location("public_candidate", stage / "candidate.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # allow module-local fitted classes in pickle
    spec.loader.exec_module(module)
    if not all(callable(getattr(module, name, None))
               for name in ("fit_identifier", "predict_rollout")):
        raise ValueError("candidate must expose both blind interface functions")
    return module


def main():
    phase = sys.argv[1]
    stage = Path.cwd().resolve()
    sys.dont_write_bytecode = True
    restrict_io(stage)
    with np.load(stage / "public.npz", allow_pickle=False) as f:
        view = {}
        for name in f.files:
            a = f[name]
            view[name] = np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)
    with contextlib.redirect_stdout(sys.stderr):
        module = load_candidate(stage)
        if phase == "fit":
            model = module.fit_identifier(view)
            with (stage / "model.bin").open("wb") as stream:
                pickle.dump(model, stream, protocol=5)
        elif phase == "predict":
            with (stage / "model.bin").open("rb") as stream:
                model = pickle.load(stream)
            output = module.predict_rollout(model, view)
            structure = model.get("identified_structure", {}) if isinstance(model, dict) else {}
            if isinstance(output, dict):
                if set(output) - {"prediction", "structure", "intervals", "uncertainty_reason"}:
                    raise ValueError("candidate returned undocumented outputs or self-scored metrics")
                structure = output.get("structure", structure)
                if "intervals" in output:
                    np.save(stage / "intervals.npy", output["intervals"], allow_pickle=False)
                if reason := output.get("uncertainty_reason"):
                    if not isinstance(reason, str):
                        raise ValueError("uncertainty_reason must be text")
                    (stage / "reason.txt").write_text(reason, encoding="utf-8")
                output = output["prediction"]
            if not isinstance(structure, dict):
                raise ValueError("structure must be a JSON object")
            (stage / "structure.json").write_text(json.dumps(structure, allow_nan=False), encoding="utf-8")
            np.save(stage / "prediction.npy", output, allow_pickle=False)
        else:
            raise ValueError(f"unexpected phase: {phase}")


if __name__ == "__main__":
    main()
