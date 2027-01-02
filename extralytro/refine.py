"""The last step of the 3x render: a small network that sharpens and cleans it.

It learned from the camera alone. Whole lenslets were hidden from the render, and the
network was rewarded for predicting what their sensor pixels had recorded. It never
saw a picture from elsewhere, so it has no faces or textures to invent.

It runs on plain numpy, so it needs no AI install. Weights: refine.npz.

clean() is a second one, for dim photos (dimlight.npz). It learned from well-lit photos of
the same camera, darkened and given the noise of its sensor at full gain, with the picture
made from the untouched photo as the answer.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = 12


@lru_cache(2)
def _weights(name="refine"):
    try:
        with np.load(os.path.join(_HERE, name + ".npz")) as z:
            return {k: z[k].astype(np.float32) for k in z.files}
    except OSError:
        return None


def available(name="refine"):
    return _weights(name) is not None


def _conv(x, w, b, stride=1):
    """3x3 or 1x1 convolution of (C, H, W), as one matrix product per strip."""
    k = w.shape[2]
    r = k // 2
    x = np.pad(x, ((0, 0), (r, r), (r, r)))
    v = np.lib.stride_tricks.sliding_window_view(x, (k, k), (1, 2))[:, ::stride, ::stride]
    v = v.transpose(0, 3, 4, 1, 2)
    m = w.reshape(len(w), -1)
    out = np.empty((len(w),) + v.shape[3:], np.float32)

    def strip(a):
        s = v[:, :, :, a:a + 32]
        out[:, a:a + 32] = (m @ s.reshape(m.shape[1], -1)).reshape(-1, *s.shape[3:]) + b[:, None, None]
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        list(pool.map(strip, range(0, v.shape[3], 32)))
    return out


def _double(x):
    """Twice the size, bilinear."""
    for ax in (1, 2):
        p = np.pad(x, [(1, 1) if i == ax else (0, 0) for i in range(3)], mode="edge")
        n = x.shape[ax]
        before, here, after = (np.take(p, range(i, i + n), ax) for i in range(3))
        shape = list(x.shape)
        shape[ax] *= 2
        x = np.stack([0.25 * before + 0.75 * here, 0.75 * here + 0.25 * after], ax + 1).reshape(shape)
    return x


def refine(x):
    """(INPUTS, H, W) from direct.render() -> (H, W), the better version of x[0]."""
    q = _weights()
    H, W = x.shape[1:]

    def layer(name, h, stride=1):
        return _conv(h, q[name + ".weight"], q[name + ".bias"], stride)

    def relu(name, h, stride=1):
        return np.maximum(layer(name, h, stride), 0)
    h = np.pad(x, ((0, 0), (0, -H % 4), (0, -W % 4)), mode="edge")
    a = relu("a.1", relu("a.0", h))
    b = relu("b.1", relu("b.0", relu("d1", a, 2)))
    h = relu("m.2", relu("m.1", relu("m.0", relu("d2", b, 2))))
    h = relu("e.1", relu("e.0", b + _double(layer("u2", h))))
    h = relu("f.1", relu("f.0", a + _double(layer("u1", h))))
    return x[0] + layer("o", h)[0, :H, :W]


def clean(x):
    """(15, H, W) from direct._low_light() -> (3, H, W), the better version of x[12:]."""
    q = _weights("dimlight")
    H, W = x.shape[1:]

    def layer(name, h, stride=1):
        return _conv(h, q[name + ".weight"], q[name + ".bias"], stride)

    def block(name, h):
        g = h
        for i in (0, 1):
            g = np.maximum(layer(f"{name}.{i}", g), 0)
        return h + g
    h = np.pad(x, ((0, 0), (0, -H % 8), (0, -W % 8)), mode="edge")
    for i in (0, 1):
        h = np.maximum(layer(f"a.{i}", h), 0)
    kept = []
    for i in range(3):
        kept.append(h)
        h = block(f"m.{i}", np.maximum(layer(f"d.{i}", h, 2), 0))
    for i in (2, 1, 0):
        h = block(f"e.{i}", kept[i] + _double(layer(f"u.{i}", h)))
    return x[12:] + layer("o", h)[:, :H, :W]
