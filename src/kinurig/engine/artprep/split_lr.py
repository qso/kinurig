"""Assign complete connected ink islands in character-relative coordinates."""

import cv2
import numpy as np


def split_bilateral_layer(rgba, center_x, alpha_thresh=20, min_px=15):
    _, labels, stats, centers = cv2.connectedComponentsWithStats(
        (rgba[..., 3] > alpha_thresh).astype("uint8")
    )
    valid = stats[:, cv2.CC_STAT_AREA] >= min_px
    valid[0] = False
    return tuple(
        np.where((valid & side)[labels, None], rgba, 0)
        for side in (centers[:, 0] > center_x, centers[:, 0] <= center_x)
    )


def split_facial_lineart(lineart_rgba, eyewhite_l_bbox, eyewhite_r_bbox, center_x):
    _, labels, stats, centers = cv2.connectedComponentsWithStats(
        (lineart_rgba[..., 3] > 12).astype("uint8")
    )
    parts = {}
    for i in range(1, len(stats)):
        if stats[i, cv2.CC_STAT_AREA] < 4:
            continue
        x, y = centers[i]
        side = "l" if x > center_x else "r"
        x0, y0, x1, y1 = eyewhite_l_bbox if side == "l" else eyewhite_r_bbox
        if y > y1 and abs(x - center_x) < abs((x0 + x1) / 2 - center_x) * 0.8:
            key = "mouth_close"
        elif y < y0 - (y1 - y0) * 0.5:
            key = "eyebrow_" + side
        elif y >= y1 - (y1 - y0) * 0.12:
            key = "eyelash_lower_" + side
        else:
            key = "eyelash_" + side
        if key not in parts:
            parts[key] = np.zeros_like(lineart_rgba)
        mask = labels == i
        parts[key][mask] = lineart_rgba[mask]
    # A small nose mark can share the midline search area with the lips.
    # Keep its pixels out of both the mouth deformer and the mouth-fit bounds.
    if "mouth_close" in parts:
        lip = parts["mouth_close"]
        _, islands, boxes, centers = cv2.connectedComponentsWithStats(
            (lip[..., 3] > 12).astype("uint8")
        )
        upper = max(
            eyewhite_l_bbox[3] - eyewhite_l_bbox[1], eyewhite_r_bbox[3] - eyewhite_r_bbox[1]
        )
        bottom = max((cy for _, cy in centers[1:]), default=0)
        for i in range(1, len(boxes)):
            if bottom - centers[i, 1] > 0.6 * upper and boxes[i, 2] < 0.3 * upper:
                lip[islands == i] = 0
    return parts
