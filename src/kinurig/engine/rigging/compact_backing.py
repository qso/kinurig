"""Fit only the hidden part of a short, continuous backing to the moving silhouette.

A small mesh can contain a large unsupported corner. Limit each vertex by
the nearest rendered outline, then protect triangles and interpolate the
remaining room between measured pitches. All offsets are in model pixels.
"""

import numpy as np
from scipy.spatial.distance import cdist

from .mesh_fit import area, changes_for, relative_deltas
from .turn_space import X, Y


def _limit_strain(coordinates, bounds):
    # A displacement cannot grow faster than the distance from a constrained
    # neighbour. Use blocks so a dense mesh does not need a full distance matrix.
    result = np.empty_like(bounds)
    for i in range(0, len(bounds), 128):
        block = slice(i, i + 128)
        result[block] = (cdist(coordinates[block], coordinates) + bounds).min(axis=1)
    return result


def _preserve_area(state, triangles, coordinates, sign, bounds):
    # For an X-only displacement, signed triangle area is affine. Reduce
    # only the contributions that would squeeze the triangle. Verify again
    # on the exported native mesh, including interpolation between keys.
    signed = area(state, triangles)
    y = state[triangles, 1]
    derivative = (
        0.5 * sign * np.sign(signed[:, None]) * (np.roll(y, -1, axis=1) - np.roll(y, 1, axis=1))
    )
    for _ in range(12):
        change = derivative * bounds[triangles]
        thin = (change.sum(1) < -0.75 * abs(signed)) & (abs(signed) > 0.02)
        if not thin.any():
            break
        active = change[thin]
        allowed = 0.75 * abs(signed[thin]) + np.maximum(active, 0).sum(1)
        ratio = allowed / -np.minimum(active, 0).sum(1)
        scale = np.ones(len(bounds))
        np.minimum.at(scale, triangles[thin], np.where(active < 0, ratio[:, None], 1))
        bounds = _limit_strain(coordinates, scale * bounds)
    return bounds


def compact_changes(data, pair, axes, sign, mask, peak, room):
    """Keep the same neutral keys, vertex order and axis set as the source."""
    face, hair = pair
    neutral = data["xy"][face][0]
    width, height = np.ptp(neutral, axis=0)
    plate = data["xy"][hair]
    # Allow more change along the lock than across its narrowest section.
    coordinates = plate[0] * [0.8, 1.65 * width / height]
    states = {(p[X], p[Y]): row for p, row in zip(data["poses"], plate, strict=True)}
    extreme = max(axes[X], key=lambda x: x * sign)
    limits = {}
    for y in (min(axes[Y]), 0, max(axes[Y])):
        measured = room[(sign, y)]
        if measured.shape != mask.shape:
            raise ValueError("Inconsistent backing vertices")
        limits[y] = _limit_strain(coordinates, np.minimum(mask * peak * width, measured))
    changes = []
    for y in axes[Y]:
        end = max(axes[Y]) if y > 0 else min(axes[Y])
        weight = y / end
        budget = _preserve_area(
            states[extreme, y],
            data["tri"][hair],
            coordinates,
            sign,
            limits[0] * (1 - weight) + limits[end] * weight,
        )
        indices = np.flatnonzero(budget > 0.002 * width * peak)
        if not len(indices):
            continue
        for x in axes[X]:
            if x * sign <= 0:
                continue
            t = x / extreme
            delta = np.zeros((len(indices), 2))
            delta[:, 0] = sign * t * t * (3 - 2 * t) * budget[indices]
            local = relative_deltas(states[x, y], indices, delta)
            if local is None:
                raise ValueError("Degenerate backing key")
            changes.extend(changes_for(hair, {X: x, Y: y}, indices, local))
    return changes
