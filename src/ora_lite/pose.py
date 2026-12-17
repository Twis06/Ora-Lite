"""R10d inference heads. This module contains no fitted coefficients."""

import numpy as np
from numpy.linalg import norm

from .geometry import rot, six

N = np.newaxis

ref = [500, 0, 830]


def concat(*xs):
    return np.concatenate([a.reshape(len(a), -1) for a in xs], 1)


def clipped(x, maxmm):
    return x * np.minimum(1, maxmm / np.maximum(1.0e-8, norm(x, axis=-1, keepdims=True)))


def apply(model, x):
    return ((x - model["mu"]) / model["sc"]) @ model["coef"] + model["off"]


def xviews(d):
    p, r, h = d["p"], d["r"], d["hand"]
    u = d["axis"]
    z = d["z"]
    w = d["w"]
    rel = (u - p) / 115
    v = d["v"] / 45
    tg = concat(
        h,
        (u - ref) / 100,
        z[:, 2:5] * 8,
        z[:, 5:],
        (p - ref) / 170,
        six(r) * 0.35,
        h[:, 2:3] * (u - ref) / 120,
    )
    wr = concat(
        h,
        six(r),
        w[:, :2] * 2,
        w[:, 2:] * 1.2,
        d["wr"] / 125,
        v,
        (p - ref) / 120,
        d["stage"][:, :2],
    )
    comb = concat(
        (d["loc"] - u) / 55,
        d["vis"][:, 16:],
        rel,
        (p - ref) / 105,
        w[:, :5],
        h,
        d["wr"] / 140,
        z[:, 2:6],
        six(r),
        v,
    )
    return tg, wr, comb


def local(d, x):
    return np.einsum("bij,bi->bj", d["r"], x)


def world(d, x):
    return np.einsum("bij,bj->bi", d["r"], x)


def point(models, d):
    t, w, c = xviews(d)
    a = d["axis"] + clipped(apply(models[0], t), 118)
    b = d["p"] + clipped(world(d, apply(models[1], w)), 340)
    st = d["loc"] + clipped(apply(models[2], c), 115)
    # Suppress bad parallax, border truncation and disagreement. Fallback uses learned top-view grasp offset.
    beta = 0.28 * d["w"][:, 7:8] * np.exp(-norm(b - a, axis=1, keepdims=True) / 105)
    alpha = 0.14 + 0.46 * d["score"]
    g = a + alpha * (st - a) + beta * (b - a)
    return a, b, g


def desc(d, models, only_top=False):
    a, b, q = point(models, d)
    q = a if only_top else q
    z = d["stage"]
    gl = z[:, 2:3]
    rel = q - d["p"]
    rel = rel * (1 - gl) + gl * (-d["dc"])
    p = d["p"]
    r = d["r"]
    t = d["hand"]
    v = d["v"]
    v2 = d["v2"]
    w = d["w"]
    h, blue, handle = t.T
    ster = concat((q - a) / 38, clipped(b - a, 90) / 100, d["score"], w[:, :5], d["dw"][:, :3])
    ster *= float(not only_top)
    body = concat(
        (p - ref) / 105,
        d["rel"] / 190,
        v / 64,
        v2 / 78,
        (v - v2) / 50,
        d["dr"][:, [1, 2, 4, 5]],
        z,
        gl * d["dc"] / 145,
    )
    return (
        body,
        concat(rel / 120, local(d, rel) / 150, six(r) * 0.4, d["rc"] * 0.34, ster * 0.52),
        t,
        q,
    )


def sq(x, y):
    return np.maximum(0, (x * x).sum(1)[:, N] + (y * y).sum(1)[N, :] - 2 * x @ y.T)


def fmap(d, geo, known, top):
    body, xyz, t, g = desc(d, geo, top)
    f = concat(body, xyz, t * ([1.55, 1.75, 1.3] if known else [0.40, 0.39, 0.68]))
    return f


def query(m, d):
    x = fmap(d, m["geo"], bool(m["known"]), bool(m["top"]))
    dist = np.sqrt(sq(x, m["f"])) / m["sc"]
    ker = (1 + dist) * np.exp(-dist)
    kr = ker @ m["coef"] + m["bias"]
    k = min(len(m["f"]), 10 if m["known"] else 23)
    ii = np.argpartition(dist, k - 1, axis=1)[:, :k]
    a = np.take_along_axis(dist, ii, 1)
    a = 1 / (a + 0.075) ** 3
    v = m["q"][ii]
    near = (a[:, :, N] * v).sum(1) / a.sum(1)[:, N]
    pred = kr * 0.62 + near * 0.38
    return pred, dist.min(1)


def postx(d, geo, base):
    b, g, t, pt = desc(d, geo)
    return concat(
        b * 0.8, g * 0.78, t, d["dc"] / 95, d["rc"], d["dw"][:, :5], base[:, :15] / 80
    )


def expert(m, d):
    base, dist = query(m, d)
    extra = apply(m["post"], postx(d, m["geo"], base))
    gate = d["stage"][:, 2:3] * (1 - 0.5 * d["stage"][:, 3:4])
    extra *= gate
    dp = clipped(extra[:, :15].reshape(-1, 5, 3), 23)
    dr = np.clip(extra[:, 15:].reshape(-1, 5, 6) / 100, -0.09, 0.09)
    return (
        base[:, :15].reshape(-1, 5, 3),
        base[:, 15:].reshape(-1, 5, 6) / 100 + [1, 0, 0, 0, 1, 0],
        dp,
        dr,
        dist,
    )


def load_model(path):
    data = dict(np.load(path, allow_pickle=False))

    def dec(prefix):
        return {k[len(prefix) :]: v for k, v in data.items() if k.startswith(prefix)}

    return dict(
        **{k: v for k, v in data.items() if "_" not in k},
        geo=[dec("geo%d_" % i) for i in range(3)],
        post=dec("post_"),
    )


def inputs(d, p, geo, known):
    body, st, t, g = desc(d, geo)
    h = d["stage"]
    y = p.mean(1)
    dir = y / np.maximum(norm(y, axis=1, keepdims=True), 16)
    k = np.c_[y / 55, (p[:, -1] - p[:, 0]) / 25, dir * 0.60]
    rel = clipped(g - d["p"], 250)
    loc = local(d, rel)
    return concat(
        body * 0.69,
        st * 0.60,
        t * ([1.55, 1.6, 1.3] if known else [0.28, 0.26, 0.5]),
        k * 0.67,
        h[:, :4] * 0.42,
        clipped(rel - y, 125) / 245,
        loc / 380,
    )


def radial(x, y, scale):
    d = np.sqrt(sq(x, y)) / scale
    return (1 + d) * np.exp(-d), d


def corrections(m, d, base):
    known = bool(m["known"])
    x = inputs(d, base, m["geo"], known)
    K, r = radial(x, m["features"], float(m["scale"]))
    cl = d["stage"][:, 2:3]
    full = K @ m["beta"][0]
    contact = K @ m["beta"][1]
    krr = (full * (1 - 0.38 * cl) + 0.38 * cl * contact).reshape(-1, 5, 3)
    dist = r.min(1)
    weight = np.exp(-(r**2) * (2.2 if known else 1.6)) * m["trust"][None]
    localfit = (weight @ m["res"] / np.maximum(weight.sum(1)[:, None], 1.0e-6)).reshape(
        -1, 5, 3
    )
    b, ori, e, dr, _ = expert(m, d)
    a = clipped(krr, 20)
    near = clipped(localfit, 24)
    agree = np.exp(-norm(a - near, axis=2, keepdims=True) / 14)
    evidence = np.clip(1.28 - 0.69 * dist, 0.12, 1.0)[:, None, None]
    robust = (0.76 * a + 0.24 * near) * (0.46 + 0.54 * agree) * evidence
    step = clipped(b + 0.62 * e - base, 45)
    alpha = cl * evidence[:, :, 0] * 0.18
    return dict(
        robust=robust,
        post=cl[:, N] * e * 0.38,
        dual=evidence * step * 0.25,
        localfit=near * evidence,
        kernel=a * evidence,
        ori=six(rot(ori + 0.64 * dr)),
        alpha=alpha,
        contact=contact.reshape(-1, 5, 3) * cl[:, N] * evidence,
    )


class Carry:
    def __init__(self):
        self.prev = None
        self.momentum = 0.0

    def step(self, d, b):
        # Require sustained contact, a consistent planned direction and actual translation.
        xy = b[0, :, :2]
        aim = xy.mean(0)
        speed = norm(aim)
        last = aim if self.prev is None else self.prev
        self.prev = aim.copy()
        recent = norm(d["v2"][0])
        g, _, held, opened, age, _ = d["stage"][0]
        consistent = np.clip((aim @ last / max(20, norm(last) * speed) - 0.5) * 2, 0.0, 1.0)
        reliable = (
            held
            * np.clip((g - 0.3) / 0.45, 0.0, 1.0)
            * np.clip(recent / 28, 0.0, 1.0)
            * consistent
        )
        # Half-observation predictor with a 20 mm correction limit, decaying during slowdown.
        self.momentum = reliable * np.clip(
            0.5 * self.momentum + 0.5 * (speed - norm(last)), 0.0, 20.0
        )
        y = b.copy()
        y[0, :, :2] += self.momentum * xy / np.maximum(norm(xy, axis=-1, keepdims=True), 10.0)
        return y


class Tracker(Carry):
    def __init__(self):
        super().__init__()
        self.conf = 0.65
        self.offset = None

    def predict(self, m, d, b):

        q = corrections(m, d, b)
        main, wrist, loc = point(m["geo"], d)
        d["stage"][0, 0]
        if self.offset is None or d["stage"][0, 2] == 0:
            self.offset = local(d, loc - d["p"])[0]
            self.conf = float(np.exp(-norm(main - wrist) / 90))
        # Frozen object-to-gripper transform through closure. Stop reporting an object on release.
        if d["stage"][0, 2] and not d["stage"][0, 3]:
            self.relative = d["r"][0] @ self.offset
        elif d["stage"][0, 3]:
            self.relative = None
        else:
            self.relative = loc[0] - d["p"][0]
        if bool(m["known"]):
            moving = self.step(d, b) - b
            y = b + (0.75 + 0.25 * self.conf) * moving
        else:
            y = b + q["post"]
        return y, q["ori"], q["alpha"]
