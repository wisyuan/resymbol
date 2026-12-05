"""Locally generated NumPy toy transitions with a redundant state register."""
import numpy as np

DIMS = {"B1": 2, "B2": 3, "B3": 4, "B4": 1, "B5": 2}


def states(rng, mode, count, size):
    dim = size if mode == "B2" else DIMS[mode]
    if mode == "B3":
        return rng.integers(0, 2, (count, dim)).astype(float)
    return rng.uniform(-1, 1, (count, dim))


def inputs(mode, x):
    if mode == "B2":
        return np.stack([np.roll(x, 1, 1), x, np.roll(x, -1, 1)], -1)
    return x


def teacher(mode, x, action):
    if mode == "B1":
        matrices = np.array([[[.7,.3],[0,.8]], [[.8,0],[-.4,.6]]])
        return x @ matrices[action].T + [.03, -.02]
    if mode == "B2":
        return inputs(mode, x) @ np.array(([.3,.61,0], [0,.52,-.21])[action])
    if mode == "B3":
        y = x.copy()
        y[:, 2+action] = x[:, [0, 1, 3-action]].sum(1) % 2
        return y
    if mode == "B4":
        return np.where(x <= .125, -.4+.23*x, .48-.32*x) + .06*action
    return np.column_stack(((.8-.1*action)*x[:, 0]-.15*x[:, 1], x[:, 0]))


class Network:
    def __init__(self, mode, seed):
        self.mode = mode
        rng = np.random.default_rng(seed)
        d = DIMS[mode]
        self.hidden = rng.normal(size=(d, 20))
        self.bias = rng.uniform(-1., 1., 20)
        self.output = []
        self.chart = rng.normal(size=3)
        self.chart /= np.linalg.norm(self.chart)

    def features(self, x):
        affine = np.concatenate([np.ones_like(x[..., :1]), x], axis=-1)
        smooth = np.tanh(x @ self.hidden + self.bias)
        # Shared hypothesis bank. Training selects the coefficients on each arm.
        gates = (x[..., :1] > np.array([-.25, -.125, 0, .125, .25])).astype(float)
        return np.concatenate([affine, smooth, gates, gates*x[..., :1]], axis=-1)

    def fit(self, x, y, action):
        z = self.features(inputs(self.mode, x))
        z = z.reshape(-1, z.shape[-1])
        target = y.reshape(-1, 1 if self.mode == "B2" else y.shape[-1])
        self.output.append(np.linalg.lstsq(z, target, rcond=1e-10)[0])

    def checkpoint(self, x):
        return x[..., None] * self.chart

    def decode(self, register):
        return register[..., 0] / self.chart[0]

    def forward_registered(self, register, a):
        x = self.decode(register)
        z = self.features(inputs(self.mode, x))
        v = z @ self.output[a]
        if self.mode == "B2":
            return v[..., 0]
        if self.mode == "B3":
            return np.rint(np.clip(v, 0, 1))
        return v

    def forward(self, x, a):
        return self.forward_registered(self.checkpoint(x), a)

    def capture_registered(self, register, blocks):
        # The register is the input to forward_registered. Norm is a derived observable.
        out = {}
        if "state" in blocks:
            out["state"] = register.copy()
        if "norm" in blocks or "features" in blocks:
            x = self.decode(register)
        if "norm" in blocks:
            out["norm"] = (x*x).sum(1)
        if "features" in blocks:
            out["features"] = self.features(inputs(self.mode, x))
        return out

    def capture(self, x, blocks):
        return self.capture_registered(self.checkpoint(x), blocks)


def roll(mode, x, actions, step):
    seq = []
    for a in actions.T:
        updated = np.empty_like(x)
        for choice in (0, 1):
            rows = a == choice
            if rows.any():
                updated[rows] = step(x[rows], choice)
        x = updated
        seq.append(x[:, :1] if mode == "B5" else x)
    return np.stack(seq, axis=1)


def fitted(mode, seed, spec, splits):
    rng = np.random.default_rng([seed, splits["weight_training"]])
    model = Network(mode, seed)
    candidate = Network(mode, seed + 733)
    for a in (0, 1):
        x = states(rng, mode, spec["train_worlds"], 4)
        if mode == "B2":
            # Mix sizes by flattening both populations of labelled local triples.
            x8 = states(rng, mode, spec["train_worlds"], 8)
            design = np.concatenate([model.features(inputs(mode, x)).reshape(-1,34),
                                     model.features(inputs(mode, x8)).reshape(-1,34)])
            y = np.r_[teacher(mode, x, a).ravel(), teacher(mode, x8, a).ravel()]
            model.output.append(np.linalg.lstsq(design, y[:, None], rcond=1e-10)[0])
        else:
            model.fit(x, teacher(mode, x, a), a)
    rng = np.random.default_rng([seed, splits["adapter_training"]])
    for a in (0, 1):
        x = states(rng, mode, spec["adapter_worlds"], 8)
        candidate.fit(x, model.forward(x, a), a)
    x = states(rng, mode, spec["adapter_worlds"], 8)
    enc = model.capture(x, {"state"})["state"]
    decoder = np.linalg.lstsq(enc.reshape(-1, 3), x.ravel(), rcond=1e-10)[0]
    scales = x.std(0) if mode != "B2" else x.std()
    if mode == "B5":
        scales = scales[:1]
    prior = .5 if mode == "B3" else 0.
    return model, candidate, decoder, np.maximum(scales, .01), prior
