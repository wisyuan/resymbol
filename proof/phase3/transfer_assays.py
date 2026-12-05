"""Public calibration, candidate transitions, and prospective perturbation schedules."""
import numpy as np


def design(x):
    return np.column_stack([x, np.ones(len(x))])


def field_inputs(x):
    return np.stack((np.roll(x, 1, axis=1), x, np.roll(x, -1, axis=1)), axis=-1)


def code(x):
    return (x @ (2 ** np.arange(x.shape[1]))).astype(int)


def calibrate(mode, observe, rng, n):
    """Fit a semantic candidate using only public resets and their measured outcomes."""
    width = {"B1": 2, "B2": 8, "B3": 4, "B4": 1, "B5": 2}[mode]
    x = rng.uniform(-1., 1., (n, width))
    if mode == "B2":
        coeff = []
        for a in (0, 1):
            samples = [x[:, :4], x]
            xx = np.concatenate([field_inputs(s).reshape(-1, 3) for s in samples])
            yy = np.concatenate([observe(s, a).ravel() for s in samples])
            coeff.append(np.linalg.lstsq(xx, yy, rcond=None)[0])
        # Hardware repeats estimate roundoff; the declared independent sensor
        # halfwidth remains a conservative bound for future differential probes.
        max_repeat = np.max(abs(observe(x, 0) - observe(x.copy(), 0)))
        return {"maps": np.stack(coeff), "noise": np.array(max(.0001, max_repeat))}
    if mode == "B3":
        cube = ((np.arange(16)[:, None] >> np.arange(4)) % 2).astype(float)
        orbit = np.tile(cube, (n // 16, 1))[rng.permutation((n // 16)*16)]
        table = []
        for a in (0, 1):
            yy = observe(orbit, a)
            table.append(np.stack([yy[code(orbit) == i].mean(0) for i in range(16)]))
        return {"table": np.stack(table)}
    if mode == "B4":
        grid = np.linspace(-1., 1., n+1)[:, None]
        y = observe(grid, 0)[:, 0]
        j = int(np.argmax(abs(np.diff(y))))
        lo, hi = grid[j, 0], grid[j+1, 0]
        maps = []
        for action in (0, 1):
            yy = observe(grid, action)
            maps.append([np.linalg.lstsq(design(grid[rows]), yy[rows], rcond=None)[0].ravel()
                         for rows in (grid[:, 0] <= lo, grid[:, 0] >= hi)])
        arms = np.array(maps)
        for _ in range(16):
            mid = (lo+hi)/2
            response = observe(np.array([[mid]]), 0)[0, 0]
            side = np.argmin(abs(arms[0] @ [mid, 1.] - response))
            if side == 0:
                lo = mid
            else:
                hi = mid
        return {"maps": arms, "bracket": np.array([lo, hi])}
    maps = []
    for a in (0, 1):
        y = observe(x, a)
        if mode == "B5":
            y = y[:, :1]
        maps.append(np.linalg.lstsq(design(x), y, rcond=None)[0])
    return {"maps": np.stack(maps)}


def reader(mode, fit, x, action):
    if mode == "B2":
        return field_inputs(x) @ fit["maps"][action]
    if mode == "B3":
        return fit["table"][action, code(x)]
    if mode == "B4":
        sides = (x[:, 0] > fit["bracket"].mean()).astype(int)
        return np.sum(design(x)*fit["maps"][action, sides], axis=1)[:, None]
    y = design(x) @ fit["maps"][action]
    return np.column_stack([y[:, 0], x[:, 0]]) if mode == "B5" else y


def schedule(mode, rng, n, fit, field_size):
    """All endpoints in the specification use these same paired world draws."""
    words = rng.integers(0, 2, (n, 8))
    requests = {}
    meta = {}
    if mode == "B1":
        x, y = rng.uniform(-.25,.25,(2,n,2))
        v, w = rng.uniform(-.35,.35,(2,n,2))
        for key, state in (("a",x),("b",x+v),("w",x+w),("vw",x+v+w),("y",y),("yv",y+v)):
            requests[key] = state, words
        for key, head in (("pq",[0,1]), ("qp",[1,0])):
            ordering = words.copy()
            ordering[:, :2] = head
            requests[key+"0"] = x, ordering
            requests[key+"1"] = x+v, ordering
    elif mode == "B2":
        x = rng.uniform(-.55, .55, (n, field_size))
        idx = rng.integers(field_size, size=n)
        eta = .25
        pulse = np.eye(field_size)[idx] * eta
        requests["a"], requests["b"] = (x-pulse, words), (x+pulse, words)
        meta.update(base=x, site=idx, dose=np.array(eta))
    elif mode == "B3":
        x = rng.integers(0, 2, (n, 4)).astype(float)
        x[:, 0] = 0.
        words.fill(0)
        for key, i, j in (("a",0,0),("b",1,0),("c01",0,1),("c11",1,1)):
            reset = x.copy()
            reset[:, 1], reset[:, 3] = i, j
            requests[key] = reset, words
        meta["initial"] = x
    elif mode == "B4":
        center = fit["bracket"].mean()
        words[:, 0] = 0
        for k, h in enumerate((.04, .01, .002)):
            # Offset the pair center to avoid querying the calibration grid again.
            midpoint = center + rng.uniform(-h/4, h/4, size=(n,1))
            left, right = ("a","b") if k == 2 else (f"left{k}",f"right{k}")
            requests[left], requests[right] = (midpoint-h/2,words), (midpoint+h/2,words)
        meta["widths"] = np.array([.04,.01,.002])
    else:
        x = rng.uniform(-.55,.55,(n,2))
        dose = rng.uniform(.16,.36,size=n) * rng.choice([-1,1],size=n)
        y = x.copy()
        y[:, 1] += dose
        requests["a"], requests["b"] = (x, words), (y, words)
        meta["dose"] = dose
    return requests, meta


def field_operator(observe, x, eta, action):
    """One-step labelled response operator in each independently reset world."""
    n, width = x.shape
    mat = np.empty((n, width, width))
    basis = eta*np.eye(width)[None, :, :]
    for start in range(0, n, 32):
        b = x[start:start+32, None, :]
        lo = observe((b-basis).reshape(-1, width), action)
        hi = observe((b+basis).reshape(-1, width), action)
        mat[start:start+32] = ((hi-lo)/(2*eta)).reshape(len(b),width,width).transpose(0,2,1)
    return mat
