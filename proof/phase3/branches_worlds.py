"""Private transitions and paired sampling for the five semantic challenges.

Public requests contain only initial observations and scheduled interventions.
Random streams for sensor errors are derived separately in the executor.
"""
import numpy as np


def field_matrix(size, action, open_end):
    site = np.arange(size)
    if action == 1:
        return np.diag(np.where(site % 2 == 0, 0.88, 0.0))
    mat = np.diag(np.where(site % 2 == 0, 0.78, 0.76))
    mat[site, (site - 1) % size] = np.where(site % 2 == 0, 0.27, 0.38)
    if open_end:
        mat[0, -1] = 0.0
    return mat


def transition(family, x, action, boundary):
    if family == "B2":
        y = np.empty_like(x)
        for a in (0, 1):
            for b in (0, 1):
                rows = (action == a) & (boundary == b)
                y[rows] = x[rows] @ field_matrix(x.shape[-1], a, b).T
        return y
    if family == "B1":
        matrices = np.array([[[0.76, 0.42], [0., 0.72]], [[0.79, 0.], [-0.38, 0.75]]])
        offsets = np.array([[0.07, -0.04], [-0.02, 0.08]])
        return np.einsum("nij,nj->ni", matrices[action], x) + offsets[action]
    if family == "B3":
        y = x.copy()
        left = action == 0
        y[left, 3] = np.sum(x[left, :3], axis=1) % 2
        y[~left, 4] = (x[~left, 3] + x[~left, 4]) % 2
        return y
    if family == "B4":
        side = (x[:, 0] >= 0.037).astype(int)
        slopes = np.array([[0.32, 0.48], [0.25, 0.20]])
        intercepts = np.array([[-0.55, 0.55], [0.55, -0.55]])
        return slopes[action, side, None] * x + intercepts[action, side, None]
    return np.column_stack((0.8*x[:, 0] - 0.15*x[:, 1], x[:, 0]))


def seeded(seed, case, stream=0):
    return np.random.default_rng(np.random.SeedSequence([seed, case, stream]))


def public_training(family, size, rng, n):
    x = rng.uniform(-1., 1., (n, size))
    ops = rng.integers(2, size=n)
    boundary = rng.integers(2, size=n)
    if family == "B3":
        # Each action sees the entire cube, independent of confirmation samples.
        code = rng.permutation(n) % 64
        ops = code // 32
        x = ((code[:, None] >> np.arange(size)) & 1).astype(float)
    y = transition(family, x, ops, boundary)
    if family != "B3":
        y += rng.uniform(-0.0001, 0.0001, y.shape)
    return {"x": x, "y": y, "ops": ops, "boundary": boundary}


def guard_observation(midpoint, rng):
    x = np.array([[midpoint]])
    value = transition("B4", x, np.array([0]), np.array([0]))[0, 0]
    return float(value + rng.uniform(-0.0001, 0.0001))


def make_request(family, size, n, rng, bracket):
    base = rng.uniform(-0.9, 0.9, (n, size))
    position = rng.integers(size, size=n)
    boundary = rng.integers(2, size=n)
    dose = rng.uniform(0.20, 0.35, n)
    schedule = rng.integers(2, size=(n, 8))
    schedule[:, :3] = np.arange(3) % 2
    schedule[1::2, :3] = [1, 0, 1]
    if family == "B1":
        v, w = rng.uniform(-0.45, 0.45, (2, n, size))
        base2 = rng.uniform(-0.9, 0.9, (n, size))
        x = np.stack((base, base+v, base+w, base+v+w, base2, base2+v, base, base), axis=1)
        offsets = np.stack((v*0, v, w, v+w, v*0, v, v*0, v*0), axis=1)
    elif family == "B2":
        v = np.eye(size)[position] * dose[:, None]
        x = np.stack((base-v, base+v), axis=1)
        offsets = np.stack((-v, v), axis=1)
    elif family == "B3":
        base = rng.integers(2, size=(n, size)).astype(float)
        x = np.broadcast_to(base[:, None], (n, 4, size)).copy()
        x[:, :, 1:3] = [[0, 0], [0, 1], [1, 0], [1, 1]]
        offsets = np.zeros_like(x)
        offsets[:, :, 1:3] = x[:, :, 1:3]
        schedule[:, 0] = 0
    elif family == "B4":
        # Midpoint is public and based only on the independent calibration split.
        mid = np.mean(bracket)
        widths = np.array([0.20, 0.10, 0.05, 0.025, 0.0125, 0.00625, 0.003125, 0.0015625, 0.00078125])
        shift = rng.uniform(-0.0001, 0.0001, n)[:, None]
        left, right = mid + shift - widths/2, mid + shift + widths/2
        x = np.stack((left, right), axis=2).reshape(n, -1, 1)
        offsets = x.copy()
        schedule[:, 0] = 0
    else:
        v = np.column_stack((np.zeros(n), dose))
        x = np.stack((base-v, base+v), axis=1)
        offsets = np.stack((-v, v), axis=1)
    ops = np.broadcast_to(schedule[:, None], (*x.shape[:2], 8)).copy()
    if family == "B1":
        ops[:, 6, :2] = [0, 1]
        ops[:, 7, :2] = [1, 0]
    return {"x": x, "offsets": offsets, "ops": ops, "boundary": boundary, "pos": position, "dose": dose}


def execute(family, request, rng, donor=False, sensor=True):
    resets = request["x"]
    n, arms, size = resets.shape
    if donor:
        # I2 runs from a separately allocated live checkpoint and applies a matched donor.
        state = np.broadcast_to(resets[:, :1], resets.shape).copy()
        np.copyto(state, resets)
    else:
        state = resets.copy()
    state = state.reshape(n*arms, size)
    boundary = np.repeat(request["boundary"], arms)
    path = []
    for actions in request["ops"].transpose(2, 0, 1):
        state = transition(family, state, actions.ravel(), boundary)
        observed = state[:, :1] if family == "B5" else state
        path.append(observed.reshape(n, arms, -1))
    out = np.stack(path, axis=2)
    if family != "B3" and sensor:
        out = out + rng.uniform(-0.0001, 0.0001, out.shape)
    return out


def field_scan(size, request, rng):
    n = len(request["x"])
    mats = np.stack([field_matrix(size, 0, b) for b in (0, 1)])
    clean = mats[request["boundary"]]
    shape = (n, size, size)
    plus, minus = (rng.uniform(-0.0001, 0.0001, shape) for _ in range(2))
    return clean + (plus - minus)/(2*request["dose"][:, None, None])


def companion(request):
    change = np.array([[1., 2.], [0., 1.]])
    inverse = np.linalg.inv(change)
    operator = change @ np.array([[0.8, -0.15], [1., 0.]]) @ inverse
    state = request["x"] @ change.T
    path = []
    for _ in range(8):
        state = state @ operator.T
        path.append((state @ inverse.T)[:, :, :1])
    return np.stack(path, axis=2)
