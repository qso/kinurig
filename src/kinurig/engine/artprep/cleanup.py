"""Remove disconnected haze while retaining soft edges around solid components."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

TRANSLUCENT_PROTECTED_TAGS = {"face_detail", "shadow", "highlight", "eyewear"}


def clean_alpha_haze(rgba, semantic_tag="", solid_alpha=128, speck_min_px=16, dilate_px=3):
    out = rgba.copy()
    if semantic_tag in TRANSLUCENT_PROTECTED_TAGS:
        return out
    if semantic_tag in {"sheer_fabric", "hair_fibres", "jewellery"}:
        # A translucent scarf can extend far outside the nearest opaque bead or trim.
        # Keep connected material with a real painted core, including intermediate alpha.
        alpha = rgba[..., 3]
        _, labels = cv2.connectedComponents((alpha > 12).astype(np.uint8))
        anchors = np.bincount(labels[alpha >= 40], minlength=int(labels.max()) + 1)
        visible = anchors >= speck_min_px
        visible[0] = False
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1)
        )
        out[cv2.dilate(visible[labels].astype(np.uint8), kernel) == 0] = 0
        return out
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (rgba[..., 3] > solid_alpha).astype("uint8")
    )
    solid = stats[:, cv2.CC_STAT_AREA] >= speck_min_px
    solid[0] = False
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
    keep = cv2.dilate(solid[labels].astype("uint8"), kernel)
    out[keep == 0] = 0
    return out


def extend_edge_color(rgba, radius=8):
    out = rgba.copy()
    empty = rgba[..., 3] == 0
    if not empty.all():
        dist, nearest = distance_transform_edt(empty, return_indices=True)
        mask = empty & (dist <= radius)
        out[mask, :3] = rgba[nearest[0][mask], nearest[1][mask], :3]
    return out
