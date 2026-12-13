"""Bounded, ink-directed weights on actual ArtMesh vertices."""

import numpy as np


def _limit_shear(v, triangles, delta, cap):
    """Project each triangle into a valid range of signed area at both extremes.

    Adding a horizontal displacement field changes the area ratio by
    1 + du/dx. Constrain that derivative on the actual triangles, including
    narrow diagonals across transparent gaps. This leaves rigid translations
    untouched. Both signs and any interpolation between them are bounded.
    """
    points = v[triangles]
    x, y = points[:, :, 0], points[:, :, 1]
    normal = np.roll(y, -1, axis=1) - np.roll(y, 1, axis=1)
    area = np.einsum("ij,ij->i", normal, x)
    valid = np.abs(area) > 1e-10
    ids = triangles[valid]
    if not len(ids):
        return np.zeros_like(delta)
    coeff = normal[valid] / area[valid, None]
    norm = np.einsum("ij,ij->i", coeff, coeff)
    out = delta.copy()
    for _ in range(48):
        slope = np.einsum("ij,ij->i", coeff, out[ids])
        violations = np.flatnonzero(abs(slope) > cap + 1e-6)
        if not len(violations):
            break
        for k in violations:
            s = np.dot(coeff[k], out[ids[k]])
            out[ids[k]] -= coeff[k] * ((s - np.clip(s, -cap, cap)) / norm[k])
    slope = np.abs(np.einsum("ij,ij->i", coeff, out[ids])).max()
    return out * (cap / max(cap, float(slope)))


def split_field(vertices, triangles, fan, size):
    """Let distinct locks lag about their junction without tearing the root."""
    v = (vertices - vertices.min(0)) / np.ptp(vertices, axis=0)
    w, h = size
    x, y = v.T
    tips = np.array([e["tip"] for e in fan["ends"]])
    roots = np.array([e["root"] for e in fan["ends"]])
    # Smooth distances to the free centre lines. As the tips separate, a
    # common translation fades into distinct local responses. Use the
    # projected lever of each branch instead of the entire hair length.
    reach = tips[:, 1] - roots[:, 1]
    depth = np.clip((y[:, None] - roots[:, 1]) / reach, 0, 1)
    centre = roots[:, 0] + (tips[:, 0] - roots[:, 0]) * depth
    width = np.clip(np.ptp(tips[:, 0]) / len(tips), 0.065, 0.21)
    dist = ((x[:, None] - centre) / width) ** 2
    dist += (np.maximum(0, y[:, None] - tips[:, 1]) / 0.09) ** 2
    weights = np.exp(-1.3 * (dist - dist.min(axis=1, keepdims=True)))
    weights /= weights.sum(axis=1, keepdims=True)
    side = np.linspace(-1, 1, len(tips))
    stroke = np.minimum(0.063, 0.109 * reach * h / w)
    if fan["confidence"] == "partial":
        stroke *= 0.68
    delta = (weights * depth**1.43) @ (stroke * side)
    return _limit_shear(v, triangles, delta, 0.34)


def tip_field(vertices, triangles, size):
    v = (vertices - vertices.min(0)) / np.ptp(vertices, axis=0)
    depth = v[:, 1]
    travel = min(0.078, 0.021 * size[1] / size[0])
    bend = np.maximum(0, (depth - 0.32) / 0.68)
    return _limit_shear(v, triangles, travel * bend**1.8, 0.18)


def displacements(offsets, sign):
    """Encode signed per-vertex offsets within the editor's 16 operation cap.

    Each bit represents a set of vertices with a common additive translation.
    Splitting motion into a handful of hard zones distorts narrow triangles.
    """
    step = float(np.max(np.abs(offsets))) / 8191
    if step < 1e-11:
        return []
    quantized = np.rint(offsets / step).astype(np.int32)
    operations = []
    for bit in range(14):
        mask = 1 << bit
        indices = np.flatnonzero(quantized & mask)
        if len(indices):
            operations.append(
                {
                    "type": "translate",
                    "delta": [step * sign * (-mask if bit == 13 else mask), 0],
                    "selection": {"indices": indices.tolist()},
                }
            )
    return operations
