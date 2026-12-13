import hashlib
import json
import os
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw

from kinurig.engine.artprep.anatomy import (
    locks_behind_shoulders,
    separate_ear_drops,
    split_ankle,
    split_jaw,
)
from kinurig.engine.artprep.drapery import skirt_and_tails
from kinurig.engine.artprep.eyes_mouth import complete_sclera, source_brow
from kinurig.engine.artprep.joints import clean_cast_shadows, complete_neck, shoulder_socket
from kinurig.engine.artprep.lips import split_painted_lips, trim_inner_mouth
from kinurig.engine.artprep.source_paint import restore_source_surfaces
from kinurig.engine.artprep.stance import apply_leg_art, register_leg_redraw
from kinurig.engine.models.schemas import LayoutManifest
from kinurig.engine.packaging.layout_manifest import write_layout_manifest
from kinurig.engine.qa.art_revision import validate_redraw


def test_nose_shadow_does_not_amputate_a_tapering_chin():
    im = Image.new("RGBA", (130, 165))
    draw = ImageDraw.Draw(im)
    draw.polygon(
        [(12, 5), (117, 5), (114, 104), (100, 125), (66, 157), (34, 132), (13, 104)], fill="#eec3a1"
    )
    draw.line([(64, 107), (68, 107)], fill="#986047", width=3)
    face = np.asarray(im)
    head, neck = split_jaw(face)
    assert neck is None
    np.testing.assert_array_equal(head, face)


def test_ear_studs_stay_on_the_face_while_hanging_chains_come_off():
    im = Image.new("RGBA", (140, 172))
    draw = ImageDraw.Draw(im)
    draw.ellipse((27, 7, 113, 154), fill="#e7bc9e")
    for x in (28, 112):
        draw.ellipse((x - 8, 82, x + 9, 106), fill="#e7bc9e")
        draw.line((x, 102, x, 130), fill="#ae6726", width=2)
        draw.ellipse((x - 6, 124, x + 6, 143), outline="#e8ad64", width=3)
    orig = np.asarray(im)
    clean, drops = separate_ear_drops(orig)
    assert {s for s, _ in drops} == {"left", "right"}
    assert clean[140, 28, 3] == clean[140, 112, 3] == 0
    assert clean[94, 28, 3] == 255
    np.testing.assert_array_equal(np.maximum.reduce([clean, *[layer for _, layer in drops]]), orig)


def test_a_crescent_sclera_has_painted_backing_inside_the_visible_aperture():
    shape = (90, 128, 4)
    white = np.zeros(shape, np.uint8)
    iris = np.zeros_like(white)
    cv2.ellipse(white, (64, 46), (40, 17), 0, 0, 360, (195, 198, 207, 255), -1)
    full = white.copy()
    cv2.ellipse(iris, (64, 46), (15, 16), 0, 0, 360, (108, 61, 28, 255), -1)
    white[iris[..., 3] > 0] = 0
    ref = np.asarray(Image.alpha_composite(Image.fromarray(full), Image.fromarray(iris)))
    fixed = complete_sclera(white, iris, ref)
    np.testing.assert_array_equal(fixed[46, 64], full[46, 64])
    assert not fixed[:24, :, 3].any()
    np.testing.assert_array_equal(complete_sclera(full, iris, ref), full)


def test_lipstick_surface_follows_each_lip_without_duplicating_seal_or_losing_neutral_colour():
    size = (120, 86)
    skin = Image.new("RGBA", size, "#f3c9a9")
    lips = Image.new("RGBA", size)
    draw = ImageDraw.Draw(lips)
    draw.polygon(
        [
            (29, 37),
            (46, 34),
            (53, 31),
            (60, 34),
            (66, 31),
            (75, 35),
            (91, 36),
            (82, 44),
            (69, 52),
            (59, 54),
            (48, 51),
            (38, 44),
        ],
        fill="#ac4f52",
    )
    draw.line([(29, 37), (41, 38), (58, 42), (74, 40), (91, 36)], fill="#6b333c", width=2)
    draw.line((49, 48, 66, 48), fill="#e48d90", width=2)
    source = Image.alpha_composite(skin, lips)
    upper, lower = split_painted_lips(np.array(lips), np.array(source), np.array(skin))
    assert upper[36, 59, 3] and lower[48, 59, 3]
    assert not np.any((upper[..., 3] > 0) & (lower[..., 3] > 0))
    seal = np.where(np.maximum(upper[..., 3:], lower[..., 3:]) != 0, 0, np.array(lips))
    assert seal[40:44, 58, 3].any()
    recomposed = skin.copy()
    for part in (seal, upper, lower):
        recomposed.alpha_composite(Image.fromarray(part))
    np.testing.assert_array_equal(recomposed, source)
    line = Image.new("RGBA", size)
    ImageDraw.Draw(line).line([(29, 37), (60, 40), (91, 36)], fill="#693d3c", width=2)
    assert (
        split_painted_lips(
            np.array(line), np.array(Image.alpha_composite(skin, line)), np.array(skin)
        )
        is None
    )


def test_open_mouth_parts_release_both_lip_edges_but_keep_the_tongue_and_teeth():
    size = (126, 86)
    cavity = Image.new("RGBA", size)
    draw = ImageDraw.Draw(cavity)
    draw.ellipse((21, 16, 105, 67), fill="#ad3d48")
    draw.ellipse((23, 23, 103, 55), fill="#4c2525")
    tongue = Image.new("RGBA", size)
    draw = ImageDraw.Draw(tongue)
    draw.ellipse((43, 43, 83, 55), fill="#d16e70")
    draw.line((49, 63, 78, 63), fill="#bd4a54", width=3)
    teeth = Image.new("RGBA", size)
    draw = ImageDraw.Draw(teeth)
    draw.ellipse((39, 25, 87, 33), fill="#fff4ec")
    draw.line((49, 18, 78, 18), fill="#bd4a54", width=2)
    variant = Image.alpha_composite(Image.alpha_composite(cavity, tongue), teeth)
    parts = {
        "mouth_open": np.array(cavity),
        "tongue": np.array(tongue),
        "upper_teeth": np.array(teeth),
    }
    report = trim_inner_mouth(parts, np.array(variant))
    assert all(count > 0 for count in report["removed_pixels"].values())
    assert parts["mouth_open"][35, 63, 3] == 255
    assert parts["tongue"][49, 63, 3] == 255
    assert parts["upper_teeth"][29, 63, 3] == 255
    for part in parts.values():
        assert part[18, 63, 3] == part[63, 63, 3] == 0


def test_two_separate_tapered_mouth_corners_do_not_become_two_lips():
    skin = Image.new("RGBA", (120, 80), "#efbd98")
    strokes = Image.new("RGBA", skin.size)
    draw = ImageDraw.Draw(strokes)
    left_corner = [(25, 34), (29, 34), (45, 38), (48, 39), (45, 41), (39, 40), (26, 38)]
    draw.polygon(left_corner, fill="#865952")
    draw.polygon([(120 - x, y) for x, y in left_corner], fill="#865952")
    draw.ellipse((54, 49, 65, 51), fill="#e7b091")
    assert (
        split_painted_lips(
            np.array(strokes), np.array(Image.alpha_composite(skin, strokes)), np.array(skin)
        )
        is None
    )


def test_brow_outline_recovers_the_original_fill_instead_of_carrying_skin():
    bare = np.empty((90, 140, 4), np.uint8)
    bare[:] = [233, 192, 163, 255]
    im = Image.fromarray(bare)
    poly = [(32, 41), (54, 30), (82, 28), (107, 40), (83, 34), (50, 39)]
    ImageDraw.Draw(im).polygon(poly, fill="#5f3730")
    template = Image.new("RGBA", im.size)
    ImageDraw.Draw(template).line([*poly, poly[0]], fill="#34231f", width=2)
    painted = source_brow(
        np.asarray(template), np.asarray(im), bare, np.zeros(bare.shape[:2], np.uint8)
    )
    assert painted[33, 65, 3] > 230
    np.testing.assert_allclose(painted[33, 65, :3], [95, 55, 48], atol=1)
    assert painted[55, 65, 3] == 0


def test_shoulder_votes_distinguish_foreground_and_rear_curls():
    size = (140, 180)
    lock = Image.new("RGBA", size)
    ImageDraw.Draw(lock).ellipse((23, 30, 48, 142), fill="#a93830")
    cloth = Image.new("RGBA", size)
    ImageDraw.Draw(cloth).polygon([(31, 79), (109, 78), (129, 172), (12, 172)], fill="#235889")
    a, b = np.asarray(lock), np.asarray(cloth)
    face = (49, 15, 97, 70)
    front, rear = locks_behind_shoulders(a, np.asarray(Image.alpha_composite(lock, cloth)), b, face)
    assert not front.any()
    np.testing.assert_array_equal(a, rear)
    front, rear = locks_behind_shoulders(a, np.asarray(Image.alpha_composite(cloth, lock)), b, face)
    assert not rear.any()
    np.testing.assert_array_equal(a, front)


def test_a_raised_arm_leaves_a_painted_socket_while_the_neutral_outline_is_unchanged():
    arm = Image.new("RGBA", (180, 220))
    ImageDraw.Draw(arm).polygon(
        [
            (58, 32),
            (73, 30),
            (88, 36),
            (72, 66),
            (53, 109),
            (37, 169),
            (24, 198),
            (13, 193),
            (21, 156),
            (36, 101),
            (47, 62),
        ],
        fill="#d39c7e",
    )
    shirt = Image.new("RGBA", arm.size)
    ImageDraw.Draw(shirt).polygon(
        [(82, 25), (120, 24), (159, 202), (60, 202), (70, 94), (78, 62)], fill="#243344"
    )
    original = np.asarray(arm)
    limb = original.copy()
    socket = shoulder_socket(limb, np.asarray(shirt), 100)
    assert np.count_nonzero(socket[..., 3] > 200) > 150
    expanded = (limb[..., 3] > 220) & (original[..., 3] == 0)
    assert expanded.any() and np.all(np.asarray(shirt)[expanded, 3] == 255)
    rest = Image.alpha_composite(
        Image.alpha_composite(Image.fromarray(socket), Image.fromarray(limb)), shirt
    )
    np.testing.assert_array_equal(np.asarray(rest), np.asarray(Image.alpha_composite(arm, shirt)))
    raised = Image.fromarray(limb).rotate(-90, center=(71, 40))
    covered = Image.alpha_composite(raised, shirt)
    exposed = (socket[..., 3] > 220) & (np.asarray(covered)[..., 3] == 0)
    assert exposed.sum() > 100
    np.testing.assert_allclose(np.median(socket[exposed, :3], axis=0), [211, 156, 126], atol=1)


def test_swinging_hem_shadow_lifts_from_receiver_using_independent_skin(tmp_path):
    size = (180, 220)
    limb_dir = tmp_path / "bare"
    limb_dir.mkdir()
    for i, x in enumerate([100, 20], 1):
        bare = Image.new("RGBA", size)
        ImageDraw.Draw(bare).rectangle((x, 36, x + 38, 205), fill="#e7bd96")
        bare.save(limb_dir / f"layer{i}.png")
    leg = Image.new("RGBA", (39, 170), "#e7bd96")
    draw = ImageDraw.Draw(leg)
    draw.rectangle((2, 55, 36, 61), fill="#906051")
    draw.rectangle((9, 120, 29, 126), fill="#533843")
    leg.save(tmp_path / "leg.png")
    Image.new("RGBA", (100, 56), "#453956").save(tmp_path / "skirt.png")
    layers = [
        {"id": "leg_l", "rect": {"left": 100, "top": 36}, "image": {"path": "leg.png"}},
        {
            "id": "skirt",
            "tags": ["bottom", "skirt"],
            "rect": {"left": 53, "top": 35},
            "image": {"path": "skirt.png"},
        },
    ]
    counts = clean_cast_shadows(layers, tmp_path, limb_dir, size)
    assert counts["leg_l"] >= 150
    with Image.open(tmp_path / "leg.png") as restored:
        assert restored.getpixel((20, 58)) == (231, 189, 150, 255)
        assert restored.getpixel((20, 123)) == leg.getpixel((20, 123))


def test_ankle_keeps_the_full_shoe_on_a_single_foot_and_recomposes():
    im = Image.new("RGBA", (120, 230))
    points = [
        (46, 8),
        (76, 8),
        (70, 92),
        (66, 161),
        (70, 184),
        (94, 202),
        (104, 213),
        (99, 219),
        (48, 216),
        (42, 191),
        (48, 158),
        (42, 82),
    ]
    ImageDraw.Draw(im).polygon(points, fill="#6a4253")
    arr = np.asarray(im)
    shaft, foot = split_ankle(arr)
    assert foot[211, 95, 3] == 255 and not shaft[211, 95, 3]
    assert shaft[145, 58, 3] == 255 and not foot[145, 58, 3]
    np.testing.assert_array_equal(
        np.asarray(Image.alpha_composite(Image.fromarray(foot), Image.fromarray(shaft))), arr
    )


def test_twin_materials_keep_neutral_shape_and_single_colour_skirt_is_preserved():
    im = Image.new("RGBA", (180, 190))
    draw = ImageDraw.Draw(im)
    for poly in [
        [(60, 48), (78, 53), (41, 171), (29, 154)],
        [(105, 51), (121, 48), (148, 156), (139, 172)],
    ]:
        draw.polygon(poly, fill="#62d2c9")
    draw.polygon(
        [(61, 18), (119, 18), (144, 82), (116, 99), (83, 81), (58, 100), (33, 84)], fill="#204657"
    )
    plate = np.asarray(im)
    parts = skirt_and_tails(plate)
    assert len(parts) == 3
    assert parts[0][154, 37, 3] and parts[1][154, 136, 3] and not parts[2][154, 37, 3]
    combined = Image.new("RGBA", im.size)
    for part in parts:
        combined.alpha_composite(Image.fromarray(part))
    np.testing.assert_array_equal(np.asarray(combined), plate)
    plain = plate.copy()
    plain[plain[..., 3] > 0, :3] = [92, 67, 64]
    assert not skirt_and_tails(plain)


def test_source_paint_keeps_hidden_garment_free_of_moving_brooch(tmp_path):
    layers = []
    for key, color, bounds in (
        ("shirt", "#436591", (12, 12, 70, 68)),
        ("pin", "#d79b29", (34, 25, 45, 40)),
    ):
        l, t, r, b = bounds
        im = Image.new("RGBA", (r - l, b - t), color)
        im.save(tmp_path / f"{key}.png")
        layers.append(
            {
                "id": key,
                "image": {"path": f"{key}.png", "width": im.width, "height": im.height},
                "rect": {"left": l, "top": t, "width": im.width, "height": im.height},
            }
        )
    source = Image.new("RGBA", (84, 80))
    draw = ImageDraw.Draw(source)
    draw.rectangle((12, 12, 69, 67), fill="#3f6d93")
    draw.rectangle((34, 25, 44, 39), fill="#f2be32")
    restore_source_surfaces(layers, tmp_path, np.asarray(source))
    with Image.open(tmp_path / "shirt.png") as shirt:
        assert shirt.getpixel((39 - 12, 33 - 12)) == (67, 101, 145, 255)
        assert shirt.getpixel((19 - 12, 29 - 12)) == (63, 109, 147, 255)


def test_hollow_pendant_does_not_leave_engraved_line_on_its_hair_receiver(tmp_path):
    size = (130, 150)
    hair = Image.new("RGBA", size, "#743f33")
    ring = Image.new("RGBA", (44, 53))
    ImageDraw.Draw(ring).ellipse((1, 1, 42, 52), outline="#ab7c45", width=3)
    hair.save(tmp_path / "hair.png")
    ring.save(tmp_path / "ring.png")
    reference = hair.copy()
    # The original flattened art has an additional dark engraving inside the hoop.
    ImageDraw.Draw(reference).ellipse((48, 61, 75, 94), outline="#502e26", width=3)
    reference.alpha_composite(ring, (40, 50))
    layers = [
        {
            "id": "lock",
            "tags": ["hair", "back"],
            "image": {"path": "hair.png"},
            "rect": {"left": 0, "top": 0, "width": 130, "height": 150},
        },
        {
            "id": "drop",
            "tags": ["ear", "accessory", "pendant"],
            "image": {"path": "ring.png"},
            "rect": {"left": 40, "top": 50, "width": 44, "height": 53},
        },
    ]
    restore_source_surfaces(layers, tmp_path, np.asarray(reference))
    with Image.open(tmp_path / "hair.png") as result:
        np.testing.assert_array_equal(
            np.array(result)[55:101, 45:79], np.array(hair)[55:101, 45:79]
        )


def test_v_cut_neck_uses_continuous_registered_artist_skin_beneath_jaw():
    size = (150, 175)
    neck = Image.new("RGBA", size)
    ImageDraw.Draw(neck).polygon(
        [(48, 90), (75, 109), (103, 90), (106, 138), (134, 153), (80, 163), (18, 151), (46, 135)],
        fill="#bd896c",
    )
    art = neck.copy()
    ImageDraw.Draw(art).rounded_rectangle((48, 62, 102, 138), radius=7, fill="#e4ac8a")
    face = Image.new("RGBA", size)
    ImageDraw.Draw(face).ellipse((22, 12, 132, 115), fill="#f3caab")
    got = complete_neck(np.array(neck), np.array(face), np.array(art))
    assert got[89, 75].tolist() == [228, 172, 138, 255]
    assert got[80, 10, 3] == 0
    np.testing.assert_array_equal(got[151:], np.asarray(neck)[151:])


def test_artist_reposed_boot_keeps_original_upper_skin_and_registered_knee():
    original = Image.new("RGBA", (150, 220))
    draw = ImageDraw.Draw(original)
    draw.polygon(
        [
            (68, 8),
            (95, 9),
            (91, 89),
            (94, 164),
            (126, 202),
            (123, 213),
            (99, 212),
            (76, 181),
            (65, 98),
        ],
        fill="#265365",
    )
    art = Image.new("RGBA", (75, 180))
    ImageDraw.Draw(art).polygon(
        [
            (21, 1),
            (45, 1),
            (45, 64),
            (42, 136),
            (50, 164),
            (47, 175),
            (23, 175),
            (19, 162),
            (24, 135),
        ],
        fill="#2b5b63",
    )
    old = np.asarray(original)
    fixed, seam = register_leg_redraw(old, np.asarray(art), 0.2)
    np.testing.assert_array_equal(fixed[:seam], old[:seam])
    rows = np.flatnonzero((fixed[..., 3] > 130).any(axis=1))
    assert rows[-1] >= 211 and len(rows) == rows[-1] - rows[0] + 1
    x_ankle = np.median(np.flatnonzero(fixed[181, :, 3] > 130))
    x_toe = np.median(np.flatnonzero(fixed[207, :, 3] > 130))
    assert abs(x_toe - x_ankle) < 7


def test_local_stance_revision_preserves_base_files_and_reconstructs_exact_reference_mask(tmp_path):
    previous = tmp_path / "approved"
    previous.mkdir()
    size = (144, 232)
    original = Image.new("RGBA", size)
    ImageDraw.Draw(original).polygon(
        [
            (59, 22),
            (83, 22),
            (80, 100),
            (82, 179),
            (117, 211),
            (116, 219),
            (95, 220),
            (65, 190),
            (56, 102),
        ],
        fill="#314f5f",
    )
    leg, foot = split_ankle(np.asarray(original))
    layers = []
    for name, plate, tags, ref in [
        ("Original", original, [], True),
        ("foot_r", Image.fromarray(foot), ["foot", "right"], False),
        ("leg_r", Image.fromarray(leg), ["leg", "right"], False),
    ]:
        filename = "original.png" if ref else f"{name}.png"
        plate.save(previous / filename)
        layers.append(
            {
                "name": name,
                "id": None if ref else name,
                "tags": tags,
                "reference": ref,
                "image": {"path": filename, "width": 144, "height": 232},
                "rect": {"left": 0, "top": 0, "width": 144, "height": 232},
            }
        )
    manifest = LayoutManifest.model_validate(
        {"name": "test", "canvas": {"width": 144, "height": 232}, "layers": layers}
    )
    source = write_layout_manifest(manifest, previous / "layout_manifest.json")
    old = {p.name: p.read_bytes() for p in previous.iterdir()}
    candidate = tmp_path / "candidate"
    shutil.copytree(previous, candidate, copy_function=os.link)
    art = tmp_path / "art"
    art.mkdir()
    fresh = Image.new("RGBA", (63, 178))
    ImageDraw.Draw(fresh).polygon(
        [
            (20, 4),
            (44, 4),
            (42, 94),
            (40, 143),
            (45, 162),
            (42, 174),
            (23, 174),
            (19, 163),
            (24, 138),
        ],
        fill="#385a69",
    )
    fresh.save(art / "leg_r.png")
    (art / "stance.json").write_text(
        json.dumps(
            {
                "source_rgba_sha256": hashlib.sha256(original.tobytes()).hexdigest(),
                "begins_at": {"r": 0.2},
            }
        )
    )
    path = candidate / source.name
    report = apply_leg_art(path, art)
    assert {p.name: p.read_bytes() for p in previous.iterdir()} == old
    with Image.open(candidate / "original.png") as revised:
        mask = validate_redraw(source, path, original, revised)
        assert mask.sum() == report["changed_pixels"] and not mask[: report["splice_y"]["r"]].any()
        assert mask.sum() > 400
