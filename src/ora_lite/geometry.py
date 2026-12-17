"""Causal two-camera YAM Box features. All metric positions in mm, RGB inputs.
Adapted camera parameters for this implementation from amazon-far/Ora, yam_box_visual.xml and docs/real-alignment.md.
Nominal optics, not per-unit calibration. No frame index or demonstrated future at inference.
"""

import cv2
import numpy as np

from numpy.linalg import norm

H = np.array([86.0051, 0, 1704.3205])
RH = np.array([[0, -0.8660254, 0.5], [-1, 0, 0], [0, -0.5, -0.8660254]])
a = -2 * np.arctan2(0.42305, 0.906106)
RW = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
f = 360 / np.tan(np.deg2rad(29))
rw = np.array([1.7, -95, -72.7])
F = np.array([960, 540])
C = np.array([480, 180])
W = np.array([1280, 720])


def unit(x):
    return x / np.maximum(norm(x, axis=-1, keepdims=True), 1.0e-8)


def rot(x):
    a = unit(x[..., :3])
    b = unit(np.cross(a, x[..., 3:6]))
    return np.stack((a, np.cross(b, a), b), axis=-1)


def six(R):
    return np.concatenate([R[..., 0], R[..., 1]], -1)


def segment(rgb, blue, wrist):
    im = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lo, hi = ((90, 48, 30), (133, 255, 255)) if blue else ((32, 53, 48), (88, 255, 255))
    mask = cv2.inRange(im, lo, hi)
    if not wrist:
        mask[int(len(mask) * 0.93) :] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), "uint8"))
    height, width = rgb.shape[:2]
    n, lab, s, u = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        return np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    p = u[1:] / [width, height]
    a = s[1:, 4]
    r = norm((p - [0.5, 0.54]) * [1.45, 1], axis=1)
    score = a * np.exp(-(5 if wrist else 2.2) * r * r)
    i = 1 + np.argmax(score)
    x, y, w, h, count = map(int, s[i])
    edge = float(x < 2 or y < 2 or x + w >= width - 2 or y + h >= height - 2)
    if count < 14:
        return np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    conf = min(1.0, count / (230 if wrist else 65)) * (1 - 0.45 * edge)
    return np.r_[
        p[i - 1],
        w / width,
        h / height,
        np.sqrt(count / (height * width)),
        count / (w * h),
        edge,
        conf,
    ]


def project(z, w, p, R):
    a = unit(RH @ np.r_[(z[:2] * F - C) / f, 1])
    b = unit(R @ RW @ np.r_[((w[:2] - 0.5) * W) / f, 1])
    cw = p + R @ rw
    r = cw - H
    c = a @ b
    den = max(1e-6, 1 - c * c)
    s = (a @ r - c * (b @ r)) / den
    t = (c * (a @ r) - b @ r) / den
    u = H + s * a
    v = cw + t * b
    gap = norm(u - v)
    tri = (u + v) * 0.5
    table = H + (835 - H[2]) / min(a[2], -0.05) * a
    valid = 35 < t < 560 and 480 < s < 1450 and 730 < tri[2] < 1250 and den > 0.005
    trust = z[-1] * w[-1] * np.exp(-0.5 * (gap / 42) ** 2) * min(1.0, den / 0.16) * valid
    approx = table + trust * (tri - table)
    relw = cw + np.clip(48 / max(w[4], 0.05), 85, 430) * b - p
    return (
        table,
        approx,
        relw,
        trust,
        np.array([min(1.0, gap / 100), den, np.clip(t / 400, 0, 1), trust]),
    )


class History:
    def __init__(self):
        self.prev = []
        self.closed = None
        self.opened = False
        self.age = 0
        self.track = None
        self.arc = 0.0
        self.tau = 0

    def make(self, rgb, state, task):
        h = int("right" in task.lower())
        blue = "blue" in task.lower()
        handle = "handle" in task.lower()
        q = np.asarray(state, dtype="d").reshape(2, 10)[h]
        p = q[:3] * 1000
        g = q[9]
        R = rot(q[3:9])
        m = np.array([1, -1 if h else 1, 1])
        D = np.diag(m)
        r = D @ R @ np.diag([m[1], 1, 1])
        x = p * m
        z = segment(rgb[0], blue, False)
        w = segment(rgb[1 + h], blue, True)
        table, fused, wr, score, extra = project(z, w, p, R)
        if self.track is None:
            self.track = table.copy() if z[-1] > 0.1 else np.array([500, 0, 830])
        if self.closed is None and z[-1] > 0.15 and norm(table - self.track) < 180:
            self.track += 0.35 * (table - self.track)
        if self.closed is None and g >= 0.5:
            self.closed = (x, r, w)
            self.age = 0
        if self.closed is not None and g < 0.32:
            self.opened = True
        if not self.prev:
            self.first = x.copy()
            self.prev = [(x, g, r)] * 3
        a = self.prev[-1]
        b = self.prev[-2]
        vel = x - a[0]
        self.arc += norm(vel)
        v2 = (x - b[0]) * 0.5
        anchor, rc, wc = self.closed if self.closed is not None else (x, r, w)
        hold = float(self.closed is not None)
        delta = x - anchor
        stage = np.r_[
            g, g - a[1], hold, float(self.opened), min(1, self.age / 12), min(1, self.arc / 700)
        ]
        # The two-view closest point is blended with the pre-contact estimate of the stationary cup.
        start = (self.track + 0.25 * z[-1] * (table - self.track)) * m
        loc = start + score * (fused * m - start)
        vis = np.r_[z, w, extra]
        hand = np.r_[h, blue, handle].astype("d")
        if self.closed is not None:
            self.age += 1
        self.prev = (self.prev + [(x, g, r)])[-3:]
        self.tau += 1
        return dict(
            p=x,
            r=r,
            w=w,
            z=z,
            vis=vis,
            stage=stage,
            hand=hand,
            v=vel,
            v2=v2,
            m=m,
            dr=six(r @ a[2].T),
            rel=x - self.first,
            dc=delta,
            rc=six(r @ rc.T),
            dw=w - wc,
            axis=start,
            loc=loc,
            wr=wr * m,
            score=np.array([score]),
        )
