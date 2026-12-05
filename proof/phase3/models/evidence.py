"""Seal array forecasts before collecting responses, with content-addressed storage."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import beta, t

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "spec.json").read_text(encoding="utf-8"))
TAIL = SPEC["familywise"]["alpha"] / (2 * SPEC["familywise"]["bonferroni_divisor"])


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class Bundle:
    def __init__(self):
        self.names = {}
        self.arrays = {}

    def add(self, name, values):
        array = np.ascontiguousarray(values)
        token = digest(array.dtype.str.encode() + str(array.shape).encode() + array.tobytes())
        self.names[name] = token
        self.arrays.setdefault(token, array)

    def save(self, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = destination.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **self.arrays,
                                manifest=np.array(json.dumps(self.names, sort_keys=True)))
        os.replace(tmp, destination)
        return file_digest(destination)


class Reader:
    def __init__(self, path):
        self.data = np.load(path, allow_pickle=False)
        self.names = json.loads(str(self.data["manifest"]))
        self.cache = {}

    def __getitem__(self, key):
        name = self.names[key]
        if name not in self.cache:
            arr = self.data[name]
            token = digest(arr.dtype.str.encode() + str(arr.shape).encode() + arr.tobytes())
            if token != name:
                raise ValueError("corrupt array " + key)
            self.cache[name] = arr
        return self.cache[name]


def world_mse(pred, true, scale):
    normalized = (pred.astype(float) - true.astype(float)) / np.maximum(scale, .01)
    return (normalized ** 2).reshape(len(pred), -1).mean(1)


def root_ci(mse):
    """Fixed-weight delta-t approximation on mean world MSE, then monotone root."""
    n = len(mse)
    mean = mse.mean()
    width = t.isf(TAIL, n - 1) * mse.std(ddof=1) / np.sqrt(n)
    return np.sqrt(np.maximum(0., [mean, mean - width, mean + width])).tolist()


def gain_ci(first, second):
    a, b = np.sqrt(first.mean()), np.sqrt(second.mean())
    # A constant zero sample contributes zero empirical influence. Finite-world
    # coverage of rare failures is reported independently using exact limits.
    influence = np.zeros_like(first)
    if a:
        influence += (first - a*a)/(2*a)
    if b:
        influence -= (second - b*b)/(2*b)
    width = t.isf(TAIL, len(first)-1) * influence.std(ddof=1)/np.sqrt(len(first))
    return [float(a-b), float(a-b-width), float(a-b+width)]


def exact_count(mask):
    n, k = len(mask), int(np.count_nonzero(mask))
    return {"success": k, "n": n, "ci": [
        0. if k == 0 else float(beta.ppf(TAIL, k, n-k+1)),
        1. if k == n else float(beta.isf(TAIL, k+1, n-k))]}
