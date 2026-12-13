import cv2
import numpy as np
import pytest
from PIL import Image

from kinurig.engine.artprep.eyes_mouth import (
    align_and_detint_variant,
    extract_closed_lid,
    extract_open_mouth_parts,
    facial_texture_on_canvas,
    open_mouth_roi,
    register_open_eye,
    source_lip_paint,
)
from kinurig.engine.artprep.part_plan import _ears


def test_edit_registration_excludes_expression_and_samples_outside_tint():
    rng = np.random.default_rng(2)
    skin = rng.integers(40, 178, size=(160, 192, 3), dtype=np.uint8)
    original = cv2.cvtColor(skin, cv2.COLOR_RGB2RGBA)
    mask = np.zeros(original.shape[:2], np.uint8)
    mask[48:118, 70:142] = 1
    adjusted = original.copy()
    adjusted[mask > 0, :3] = [81, 96, 135]
    adjusted[..., :3] = adjusted[..., :3].astype(int) + [11, -7, 8]
    shifted = cv2.warpAffine(
        adjusted, np.float32([[1, 0, 2], [0, 1, -1]]), (192, 160), borderMode=cv2.BORDER_REFLECT
    )
    aligned = align_and_detint_variant(original, shifted, mask)
    assert np.array_equal(aligned[mask == 0], original[mask == 0])
    assert np.allclose(aligned[83, 105, :3], [81, 96, 135], atol=2)


@pytest.mark.parametrize("colour", [(255, 247, 230), (247, 77, 70), (230, 210, 107)])
def test_closed_lid_recovers_pale_and_coloured_strokes_on_dark_skin(colour):
    bare = np.full((96, 140, 4), [88, 59, 50, 255], np.uint8)
    variant = bare.copy()
    cv2.ellipse(variant, (70, 55), (31, 11), 0, 187, 353, (*colour, 255), 3)
    white = np.zeros_like(bare)
    cv2.ellipse(white, (70, 53), (30, 15), 0, 0, 360, (232, 231, 229, 255), -1)
    foreground = np.zeros(bare.shape[:2], dtype=np.uint8)
    cv2.line(foreground, (36, 13), (39, 80), 255, 5)
    variant[foreground > 0] = (61, 43, 48, 255)
    closed = extract_closed_lid(variant, bare, foreground, white)
    ys, xs = np.where(closed[..., 3] > 190)
    assert np.ptp(xs) >= 43
    assert np.ptp(ys) <= 14
    assert np.allclose(np.median(closed[ys, xs, :3], axis=0), colour, atol=4)
    assert not (foreground[ys, xs] > 0).any()


def test_skin_coloured_teeth_are_solid_and_movable_paint_is_not_left_on_cavity():
    base = np.full((96, 120, 4), [221, 203, 184, 255], np.uint8)
    variant = base.copy()
    cavity = (120, 50, 64, 255)
    teeth = (235, 220, 198, 255)  # All three channels differ from skin by less than 26.
    tongue = (216, 127, 139, 255)
    cv2.ellipse(variant, (58, 53), (28, 20), 0, 0, 360, cavity, -1)
    cv2.ellipse(variant, (58, 39), (12, 3), 0, 0, 360, teeth, -1)
    cv2.ellipse(variant, (58, 61), (15, 7), 0, 0, 360, tongue, -1)
    variant[10:30, 14:80] = [5, 12, 70, 0]
    parts = extract_open_mouth_parts(base, variant, (2, 5, 117, 93), (51, 45, 64, 48))
    assert np.array_equal(parts["upper_teeth"][39, 58], teeth)
    assert np.array_equal(parts["tongue"][61, 58], tongue)
    assert np.array_equal(parts["mouth_open"][39, 58], cavity)
    assert np.array_equal(parts["mouth_open"][61, 58], cavity)
    combined = Image.fromarray(parts["mouth_open"])
    for key in ("upper_teeth", "tongue"):
        combined.alpha_composite(Image.fromarray(parts[key]))
    pixels = np.asarray(combined)
    assert not pixels[10:30, 14:80, 3].any()
    visible = pixels[..., 3] > 0
    assert np.array_equal(pixels[visible], variant[visible])


def test_eye_span_supplies_search_area_for_a_dot_mouth():
    left, _, right, bottom = open_mouth_roi(
        (79, 90, 81, 92), [(25, 34, 47, 55), (113, 34, 135, 55)], 160
    )
    assert left < 65 and right > 97
    assert bottom > 118


def test_neutral_lip_carries_the_original_line_and_shading_away_from_the_face():
    skin = [226, 190, 172, 255]
    face = np.full((100, 100, 4), skin, np.uint8)
    reference = face.copy()
    cv2.line(reference, (36, 51), (62, 51), (90, 53, 49, 255), 1)
    cv2.ellipse(reference, (50, 55), (10, 2), 0, 0, 360, (211, 163, 152, 255), -1)
    guide = np.zeros_like(face)
    cv2.line(guide, (36, 51), (62, 51), (110, 55, 44, 255), 1)
    face[51, 40:59, :3] = [128, 79, 65]
    paint = source_lip_paint(face, reference, guide, (0, 0, 100), np.zeros((100, 100), np.uint8))
    assert np.array_equal(face[51, 50], skin)
    assert paint[55, 50, 3] > 32
    neutral = np.asarray(Image.alpha_composite(Image.fromarray(face), Image.fromarray(paint)))
    assert np.max(np.abs(neutral.astype(int) - reference)) <= 1


def test_hidden_sclera_retains_clean_white_beneath_registered_iris_and_eyelash():
    skin = np.full((96, 120, 4), [196, 154, 124, 255], np.uint8)
    white, iris, lash = [np.zeros_like(skin) for _ in range(3)]
    cv2.ellipse(white, (57, 48), (33, 15), 0, 0, 360, (236, 231, 227, 255), -1)
    cv2.circle(iris, (57, 47), 14, (132, 83, 59, 255), -1)
    cv2.circle(iris, (57, 47), 7, (65, 35, 28, 255), -1)
    cv2.ellipse(lash, (57, 48), (34, 15), 0, 184, 356, (74, 38, 36, 255), 3)
    target = Image.fromarray(skin)
    for paint in (white, iris, lash):
        target.alpha_composite(Image.fromarray(paint), (1, 0))
    result = register_open_eye(
        np.array(target),
        skin,
        np.zeros((96, 120), np.uint8),
        {"white": white, "iris": iris, "eyelash": lash},
    )
    assert np.array_equal(result["white"][47, 57], white[47, 57])
    assert np.linalg.norm(result["iris"][47, 57, :3].astype(float) - [65, 35, 28]) < 4


def test_dense_textures_share_the_same_canvas_sample_positions_across_different_crops():
    first = np.zeros((256, 256, 4), np.uint8)
    cv2.circle(first, (89, 113), 11, (230, 175, 123, 255), -1)
    second = first.copy()
    second[74, 52] = (20, 20, 20, 255)
    plates = []
    for source in (first, second):
        image = Image.fromarray(source)
        part, (x, y, w, h) = facial_texture_on_canvas(image, image.getbbox(), (10, -4, 123))
        assert part.width > w and part.height > h
        frame = Image.new("RGBA", (170, 148))
        frame.alpha_composite(part.resize((w, h), Image.Resampling.LANCZOS), (x, y))
        plates.append(np.asarray(frame)[42:61, 46:61, 3].astype(float))
    # Compare the shared marker, independent of what else determines each trim box.
    assert np.mean(np.abs(plates[0] - plates[1])) < 2


def test_ear_split_continues_the_cheek_across_a_protruding_lobe():
    h, w = 250, 200
    y, x = np.indices((h, w))
    cheek = 13 + 0.0017 * (np.arange(h) - 91) ** 2
    face = (x >= cheek[:, None]) & (x < w - cheek[:, None])
    assert not _ears(np.uint8(face) * 255, 145)
    left = np.hypot((x - 17) / 16, (y - 147) / 27) < 1
    cuts = _ears(np.uint8(face | left | left[:, ::-1]) * 255, 145)
    assert len(cuts) == 2
    for cut in cuts:
        points = np.array(cut["cheek_edge"])
        values = points[:, 0] if cut["image_side"] == "left" else w - 1 - points[:, 0]
        mid = np.interp(147, points[:, 1], values)
        assert abs(mid - cheek[147]) < 2
