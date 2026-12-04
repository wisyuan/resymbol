"""Learn a position-specific additive sensor using public controlled calibration exposures."""

import numpy as np


def encode_shell(states, *, mixing=True, gate=True, interaction=0., occluded=False, rng=None, noise=0.):
    """Display each released D-vector at four successive positions; each group belongs to one query.

    The first ceil(D/2) coordinates are foreground, the rest background.
    Private visibility and the original vector are available only to the evaluator.
    """
    x = np.asarray(states, dtype=float)
    if x.ndim != 2 or x.shape[1] < 2 or len(x) < 1:
        raise ValueError("two or more coordinates and at least one state are required")
    rng = np.random.default_rng(0) if rng is None else rng
    d = x.shape[1]
    first = (d+1)//2
    second = d-first
    pos = np.tile(np.arange(1, 5), len(x))
    visible = ((pos == 4) | (not gate)) & (not occluded)
    base = np.repeat(x, 4, axis=0)
    a = base[:, :first]
    b = base[:, first:]*visible[:, None]
    obs = np.column_stack((a, b))
    if mixing:
        obs[:, :second] += .75*b
        obs[:, first:] += .4*a[:, :second]
    obs[:, 0] += interaction*a[:, 0]*b[:, 0]
    obs += rng.uniform(-noise, noise, size=obs.shape)
    mask = np.ones((len(pos), 1), dtype=bool)
    if occluded:
        mask[:] = False
    public = {"obs":obs, "ops":np.zeros((len(pos), 1)), "times":np.arange(len(pos))[:, None],
              "mask":mask, "queries":pos[:, None]}
    return public, {"visible":visible, "states":x.copy()}


def calibration_data(states, *, mixing=True, gate=True, interaction=0., noise=0., rng=None,
                     calibration_rng=None, arm_repeats=16):
    """Training positions are externally commissioned unit-coordinate calibration stimuli.

    The four repeated factorial arms x∈{0,e₁,eⱼ,e₁+eⱼ} measure conditional
    effects and the repeated-exposure noise. All six arrays are public training data.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    states = np.asarray(states, dtype=float).reshape(-1, np.shape(states)[-1])
    d = states.shape[1]
    levels = np.zeros((4, d))
    levels[[2, 3], 0] = 1
    levels[[1, 3], (d+1)//2] = 1
    controls = np.tile(np.arange(4), arm_repeats)
    x = np.concatenate((states, levels[controls]))
    arms = np.concatenate((np.full(len(states), -1), controls))
    settings = dict(mixing=mixing, gate=gate, interaction=interaction, noise=noise)
    public, _ = encode_shell(states, rng=rng, **settings)
    arms_public, _ = encode_shell(levels[controls], rng=rng if calibration_rng is None else calibration_rng, **settings)
    result = {k:np.concatenate((v,arms_public[k])).reshape(len(x), 4, -1) for k,v in public.items()}
    result["ops"] = np.broadcast_to(arms[:,None,None], (len(x), 4, 1))
    result["targets"] = np.repeat(x[:, None], 4, axis=1)
    return result


def fit_frontend(train_data):
    x, y, arms = (np.asarray(train_data[k]) for k in ("targets", "obs", "ops"))
    if x.shape != y.shape or x.ndim != 3 or x.shape[1] != 4:
        raise ValueError("expected matched four-position public calibration trials")
    d = x.shape[-1]
    base = arms[:, 0, 0] == -1
    augmented = np.column_stack((x[base, 0], np.ones(base.sum())))
    if np.linalg.matrix_rank(augmented) != d+1:
        raise ValueError("training calibration states do not excite all sensor directions")
    forward, inverse, offsets, available = [], [], [], []
    groups = [y[arms[:,0,0] == k] for k in range(4)]
    if min(map(len,groups)) < 2:
        raise ValueError("repeated calibration exposures required on all four arms")
    cells = np.stack([group.mean(axis=0) for group in groups])
    # Four bounded cell perturbations enter the mixed contrast. Register the
    # envelope from the repeated development exposures and keep it frozen.
    tol = float(max(1e-10, sum(1.1*np.max(abs(g-m)) for g,m in zip(groups,cells,strict=True))))
    contrasts = cells[3]-cells[2]-cells[1]+cells[0]
    for k in range(4):
        weights = np.linalg.lstsq(augmented, y[base, k], rcond=None)[0]
        mat, offset = weights[:-1], weights[-1]
        forward.append(mat)
        offsets.append(offset)
        inverse.append(np.linalg.pinv(mat, rcond=max(1e-8, min(.1, tol))))
        available.append(bool(np.linalg.svd(mat, compute_uv=False)[-1] > max(1e-7, tol)))
    status = "interaction" if np.max(abs(contrasts)) > tol else "unknown" if tol >= .25 else "additive"
    return {"forward":np.array(forward), "inverse":np.array(inverse), "offsets":np.array(offsets),
            "available":available, "interaction_tolerance":tol, "status":status,
            "factorial_cells":cells.tolist(), "interaction":contrasts.tolist(),
            "conditional_foreground":[(cells[2]-cells[0]).tolist(), (cells[3]-cells[1]).tolist()],
            "conditional_background":[(cells[1]-cells[0]).tolist(), (cells[3]-cells[2]).tolist()]}


def render_query(frontend, value, position):
    """Predicted raw sensor in the learned additive regime at position 1–4."""
    if frontend["status"] != "additive":
        raise ValueError("no supported additive renderer")
    return np.asarray(value) @ frontend["forward"][position-1] + frontend["offsets"][position-1]


def transform_prefix(frontend, public_prefix):
    """Release a decoded vector only after a full cycle with a usable measurement.

    The externally disabled/occluded read head is observable as a public invalid
    acquisition mask. A permanently blind trained sensor is detected by its rank.
    """
    obs = np.asarray(public_prefix["obs"])
    positions = np.asarray(public_prefix["queries"])[:, 0].astype(int)
    if np.any(positions != np.tile(np.arange(1,5), (len(obs)+3)//4)[:len(obs)]):
        raise ValueError("unexpected or discontinuous public query schedule")
    good = np.asarray(public_prefix["mask"], dtype=bool).all(axis=1)
    events = []
    for stop in range(3, len(obs), 4):
        use = [i for i in range(stop-3, stop+1) if good[i] and frontend["available"][positions[i]-1]]
        if not use or frontend["status"] != "additive":
            return {"events":events, "status":"unknown", "reason":
                    frontend["status"] if frontend["status"] != "additive" else "no full-rank exposure",
                    "interaction":frontend["interaction"]}
        values = [(obs[i]-frontend["offsets"][positions[i]-1]) @ frontend["inverse"][positions[i]-1]
                  for i in use]
        events.append({"value":np.mean(values, axis=0).tolist(), "position":stop//4,
                       "published_at":stop, "sensor_positions":[int(positions[i]) for i in use]})
    return {"events":events, "status":"ok" if len(obs) and len(obs)%4 == 0 else "pending",
            "reason":None, "interaction":frontend["interaction"]}
