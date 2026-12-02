"""Check the reference-fix math against a direct implementation.

This does not compile CUDA. It verifies the *indexing and interpolation maths*
that the live diagnosis blamed, by running the broken expressions and the
corrected expressions in NumPy against a direct reference.
"""

from __future__ import annotations

import numpy as np

RNG = np.random.default_rng(7)
NUM_QUERIES, NUM_HEADS, HEAD_DIM = 3, 4, 5
LEVELS = [(2, 3), (3, 2), (1, 1)]
NUM_POINTS = 4


def build_inputs():
    spatial = np.array(LEVELS, dtype=np.int32)
    total = sum(h * w for h, w in LEVELS)
    value = RNG.normal(size=(total, NUM_HEADS, HEAD_DIM)).astype(np.float32)
    loc = RNG.random(size=(NUM_QUERIES, NUM_HEADS, len(LEVELS), NUM_POINTS, 2)).astype(np.float32)
    weight = RNG.random(size=(NUM_QUERIES, NUM_HEADS, len(LEVELS), NUM_POINTS)).astype(np.float32)
    weight /= weight.sum(axis=-1, keepdims=True)  # softmax-like over points
    return spatial, value, loc, weight


def reference(spatial, value, loc, weight):
    num_points = loc.shape[3]
    out = np.zeros((NUM_QUERIES, NUM_HEADS, HEAD_DIM), dtype=np.float64)
    offset = 0
    for q in range(NUM_QUERIES):
        for h in range(NUM_HEADS):
            for d in range(HEAD_DIM):
                acc = 0.0
                offset = 0
                for l, (height, width) in enumerate(spatial):
                    for p in range(num_points):
                        x = float(loc[q, h, l, p, 0]) * width - 0.5
                        y = float(loc[q, h, l, p, 1]) * height - 0.5
                        x0, y0 = int(np.floor(x)), int(np.floor(y))
                        dx, dy = x - x0, y - y0
                        v = 0.0
                        for ix, iy, wgt in (
                            (x0, y0, (1 - dx) * (1 - dy)),
                            (x0 + 1, y0, dx * (1 - dy)),
                            (x0, y0 + 1, (1 - dx) * dy),
                            (x0 + 1, y0 + 1, dx * dy),
                        ):
                            if 0 <= ix < width and 0 <= iy < height:
                                v += wgt * float(value[offset + iy * width + ix, h, d])
                        acc += float(weight[q, h, l, p]) * v
                    offset += height * width
                out[q, h, d] = acc
    return out


def broken(spatial, value, loc, weight):
    num_points = loc.shape[3]
    """The expressions in csrc/ms_deform_attn.cu, including the bugs."""
    out = np.zeros((NUM_QUERIES, NUM_HEADS, HEAD_DIM), dtype=np.float64)
    for q in range(NUM_QUERIES):
        for h in range(NUM_HEADS):
            for d in range(HEAD_DIM):
                acc = 0.0
                for l in range(len(spatial)):
                    level_offset = sum(int(spatial[k, 0]) * int(spatial[k, 1]) for k in range(l))
                    w_l = int(spatial[l, 0])  # swapped: this is H
                    h_l = int(spatial[l, 1])  # swapped: this is W
                    for p in range(num_points):
                        x = float(loc[q, h, l, p, 0]) * w_l
                        y = float(loc[q, h, l, p, 1]) * h_l
                        x0, y0 = int(x), int(y)
                        dx, dy = x - x0, y - y0
                        weight_v = float(weight[q, h, l, p])
                        cx0 = min(max(x0, 0), w_l - 1)
                        cx1 = min(max(x0 + 1, 0), w_l - 1)
                        cy0 = min(max(y0, 0), h_l - 1)
                        cy1 = min(max(y0 + 1, 0), h_l - 1)
                        interp = 0.0
                        for cx, cy, wgt in (
                            (cx0, cy0, (1 - dx) * (1 - dy)),
                            (cx1, cy0, dx * (1 - dy)),
                            (cx0, cy1, (1 - dx) * dy),
                            (cx1, cy1, dx * dy),
                        ):
                            index = ((d * NUM_HEADS + h) * (level_offset + h_l * w_l)) + cy * w_l + cx
                            interp += wgt * float(value[index % len(value), h, d]) * weight_v
                        acc += weight_v * interp
                out[q, h, d] = acc
    return out


def fixed_kernel_math(spatial, value, loc, weight):
    num_points = loc.shape[3]
    """The index arithmetic used by reference_fix/ms_deform_attn.cu."""
    out = np.zeros((NUM_QUERIES, NUM_HEADS, HEAD_DIM), dtype=np.float64)
    for q in range(NUM_QUERIES):
        for hd in range(NUM_HEADS * HEAD_DIM):
            h = hd // HEAD_DIM
            d = hd % HEAD_DIM
            acc = 0.0
            level_offset = 0
            for l, (height, width) in enumerate(spatial):
                for p in range(num_points):
                    base = ((q * NUM_HEADS + h) * len(spatial) + l) * num_points + p
                    x = float(loc[q, h, l, p, 0]) * width - 0.5
                    y = float(loc[q, h, l, p, 1]) * height - 0.5
                    x0, y0 = int(np.floor(x)), int(np.floor(y))
                    dx, dy = x - x0, y - y0

                    def load(ix: int, iy: int) -> float:
                        if ix < 0 or ix >= width or iy < 0 or iy >= height:
                            return 0.0
                        spatial_index = level_offset + iy * width + ix
                        return float(value[spatial_index, h, d])

                    interpolated = (
                        (1 - dx) * (1 - dy) * load(x0, y0)
                        + dx * (1 - dy) * load(x0 + 1, y0)
                        + (1 - dx) * dy * load(x0, y0 + 1)
                        + dx * dy * load(x0 + 1, y0 + 1)
                    )
                    acc += float(weight[q, h, l, p]) * interpolated
                level_offset += height * width
            out[q, h, d] = acc
    return out


def main() -> int:
    spatial, value, loc, weight = build_inputs()
    ref = reference(spatial, value, loc, weight)
    bad = broken(spatial, value, loc, weight)
    print("broken vs reference, max abs error:", float(np.max(np.abs(bad - ref))))

    # One level, one point: the diagnosis says the layout alone must already fail.
    one = reference(spatial[:1], value, loc[:, :, :1, :1], weight[:, :, :1, :1])
    one_bad = broken(spatial[:1], value, loc[:, :, :1, :1], weight[:, :, :1, :1])
    err = float(np.max(np.abs(one_bad - one)))
    print("broken vs reference at levels=1 points=1, max abs error:", err)
    assert err > 1e-3, "the broken layout should already fail at one point"

    fixed = fixed_kernel_math(spatial, value, loc, weight)
    print("fixed kernel math vs reference, max abs error:", float(np.max(np.abs(fixed - ref))))
    assert np.allclose(fixed, ref), "the corrected index maths must match the reference"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

