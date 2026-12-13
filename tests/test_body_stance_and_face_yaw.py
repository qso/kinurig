"""Regression tests for universal body/leg poise and natural face yaw geometry."""

from PIL import Image, ImageDraw

from kinurig.engine.artprep.underpaint_seal import prepare_compiler_layers
from kinurig.engine.qa.body_stance import evaluate_body_stance
from kinurig.engine.rigging.face_volume import place_ear_accessories_behind_face


def test_place_ear_accessories_behind_face_moves_pendants_without_breaking_other_order():
    layers = [
        {"id": "underhair", "tags": ["hair", "back"]},
        {"id": "ear_l", "tags": ["ear", "left"]},
        {"id": "ear_r", "tags": ["ear", "right"]},
        {"id": "face", "tags": ["face"]},
        {"id": "fringe", "tags": ["hair", "front"]},
        {"id": "earring_1", "tags": ["ear", "accessory", "pendant", "left"]},
        {"id": "earring_2", "tags": ["ear", "accessory", "pendant", "right"]},
        {"id": "crown", "tags": ["headwear"]},
        {"id": "special_front_clip", "tags": ["ear", "accessory", "front_of_face"]},
    ]
    ordered = place_ear_accessories_behind_face(layers)
    ids = [row["id"] for row in ordered]
    assert ids.index("ear_r") < ids.index("earring_1") < ids.index("face")
    assert ids.index("earring_2") < ids.index("face")
    assert ids.index("face") < ids.index("fringe") < ids.index("crown")
    assert ids.index("face") < ids.index("special_front_clip")


def test_evaluate_body_stance_rejects_crossed_or_buckled_legs():
    bad_crossed = {
        "status": "measured",
        "rest_min_leg_gap_px": 18.0,
        "summary": {
            "max_leg_shape_error": 0.145,
            "worst_min_leg_gap_px": -24.5,
            "max_leg_gap_drop_ratio": 0.085,
            "max_torso_shift_leg_ratio": 0.19,
            "max_torso_drop_leg_ratio": 0.068,
        },
    }
    evaluated_bad = evaluate_body_stance(bad_crossed)
    assert evaluated_bad["status"] == "review"
    assert evaluated_bad["checks"]["legs_no_crossover"] is False
    assert evaluated_bad["checks"]["leg_shape_fidelity"] is False
    assert evaluated_bad["checks"]["body_sway_bounded"] is False
    assert evaluated_bad["checks"]["body_drop_bounded"] is False

    good_poised = {
        "status": "measured",
        "rest_min_leg_gap_px": 18.0,
        "summary": {
            "max_leg_shape_error": 0.022,
            "worst_min_leg_gap_px": 15.4,
            "max_leg_gap_drop_ratio": 0.004,
            "max_torso_shift_leg_ratio": 0.032,
            "max_torso_drop_leg_ratio": 0.018,
        },
    }
    evaluated_good = evaluate_body_stance(good_poised)
    assert evaluated_good["status"] == "pass"
    assert all(evaluated_good["checks"].values())


def test_prepare_compiler_layers_seals_neck_back_hair_forehead_and_thin_lips(tmp_path):
    parts = tmp_path / "parts"
    parts.mkdir()

    # Back hair with a hollow notch behind the head
    hair = Image.new("RGBA", (300, 400), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hair)
    hd.ellipse((30, 20, 270, 380), fill=(40, 30, 55, 255))
    hd.rectangle((95, 60, 205, 160), fill=(0, 0, 0, 0))  # carved head cavity
    hair.save(parts / "hair.png")

    # Short neck ending near jaw bottom
    neck = Image.new("RGBA", (80, 60), (0, 0, 0, 0))
    ImageDraw.Draw(neck).rectangle((16, 4, 64, 59), fill=(240, 210, 195, 255))
    neck.save(parts / "neck.png")

    # Face box
    face = Image.new("RGBA", (120, 150), (240, 210, 195, 255))
    face.save(parts / "face.png")

    # Sparse fragmented forehead wisps (5 tiny slivers)
    wisps = Image.new("RGBA", (100, 80), (0, 0, 0, 0))
    wd = ImageDraw.Draw(wisps)
    for x in (10, 25, 45, 65, 85):
        wd.rectangle((x, 10, x + 3, 25), fill=(40, 30, 55, 255))
    wisps.save(parts / "wisps.png")

    # Thin 8px upper lip sliver
    Image.new("RGBA", (40, 8), (200, 80, 80, 255)).save(parts / "upper_lip.png")
    Image.new("RGBA", (40, 14), (200, 80, 80, 255)).save(parts / "lower_lip.png")
    Image.new("RGBA", (40, 30), (140, 40, 50, 255)).save(parts / "mouth_open.png")
    Image.new("RGBA", (40, 30), (220, 190, 90, 255)).save(parts / "jewel.png")

    layers = [
        {
            "id": "underhair",
            "name": "underhair",
            "tags": ["hair", "back"],
            "image": {"path": "parts/hair.png", "width": 300, "height": 400},
            "rect": {"left": 50, "top": 20, "width": 300, "height": 400},
        },
        {
            "id": "neck",
            "name": "neck",
            "tags": ["neck"],
            "image": {"path": "parts/neck.png", "width": 80, "height": 60},
            "rect": {"left": 160, "top": 195, "width": 80, "height": 60},
        },
        {
            "id": "face",
            "name": "face",
            "tags": ["face"],
            "image": {"path": "parts/face.png", "width": 120, "height": 150},
            "rect": {"left": 140, "top": 60, "width": 120, "height": 150},
        },
        {
            "id": "mouth_open",
            "name": "mouth_open",
            "tags": ["mouth", "open"],
            "image": {"path": "parts/mouth_open.png", "width": 40, "height": 30},
            "rect": {"left": 180, "top": 170, "width": 40, "height": 30},
        },
        {
            "id": "upper_lip",
            "name": "upper_lip",
            "tags": ["mouth", "open", "upperlip"],
            "image": {"path": "parts/upper_lip.png", "width": 40, "height": 8},
            "rect": {"left": 180, "top": 170, "width": 40, "height": 8},
        },
        {
            "id": "lower_lip",
            "name": "lower_lip",
            "tags": ["mouth", "open", "lowerlip"],
            "image": {"path": "parts/lower_lip.png", "width": 40, "height": 14},
            "rect": {"left": 180, "top": 178, "width": 40, "height": 14},
        },
        {
            "id": "forehead_jewel",
            "name": "forehead_jewel",
            "tags": ["headwear", "accessory"],
            "image": {"path": "parts/jewel.png", "width": 40, "height": 30},
            "rect": {"left": 180, "top": 85, "width": 40, "height": 30},
        },
        {
            "id": "forehead_wisps",
            "name": "forehead_wisps",
            "tags": ["hair", "front"],
            "image": {"path": "parts/wisps.png", "width": 100, "height": 80},
            "rect": {"left": 150, "top": 70, "width": 100, "height": 80},
        },
    ]
    sealed_dir = tmp_path / ".sealed"
    prepared, report = prepare_compiler_layers(layers, tmp_path, sealed_dir)
    ids = [r["id"] for r in prepared]

    assert report["neck_extended"] is True
    assert report["back_hair_sealed"] is True
    assert "forehead_wisps" in report["dropped_fragments"]
    assert "forehead_wisps" not in ids
    assert set(report["dropped_thin_lips"]) == {"upper_lip", "lower_lip"}
    assert "upper_lip" not in ids and "lower_lip" not in ids
    assert "forehead_jewel" in report["retagged_forehead_details"]
    jewel = next(r for r in prepared if r["id"] == "forehead_jewel")
    assert jewel["tags"] == ["face", "detail"]
    neck_out = next(r for r in prepared if r["id"] == "neck")
    assert neck_out["rect"]["top"] < 195  # extended upward behind the face
    # Sealed back hair filled the carved head cavity
    hair_out = next(r for r in prepared if r["id"] == "underhair")
    with Image.open(tmp_path / hair_out["image"]["path"]) as im:
        assert im.getpixel((150, 110))[3] > 200


def test_thigh_extension_never_protrudes_past_narrow_waist(tmp_path):
    """Simulate a narrow-waisted corset over wider thighs and verify zero waist leakage."""
    parts = tmp_path / "parts"
    parts.mkdir()

    # Face (required anchor)
    Image.new("RGBA", (60, 70), (240, 210, 195, 255)).save(parts / "face.png")

    # Wide thigh placed below a narrow waist
    leg = Image.new("RGBA", (60, 200), (240, 210, 195, 255))
    leg.save(parts / "leg_l.png")

    # Hourglass bodice/skirt: narrow at top (y=120..160, x=140..170), wide only below y=160
    garment = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
    gd = ImageDraw.Draw(garment)
    gd.rectangle((45, 0, 75, 50), fill=(30, 80, 100, 255))  # narrow waist
    gd.rectangle((10, 50, 110, 119), fill=(30, 80, 100, 255))  # wider skirt below
    garment.save(parts / "garment.png")

    layers = [
        {
            "id": "leg_l",
            "name": "leg_l",
            "tags": ["leg", "left"],
            "image": {"path": "parts/leg_l.png", "width": 60, "height": 200},
            "rect": {"left": 140, "top": 170, "width": 60, "height": 200},
        },
        {
            "id": "garment",
            "name": "garment",
            "tags": ["bottom"],
            "image": {"path": "parts/garment.png", "width": 120, "height": 120},
            "rect": {"left": 100, "top": 100, "width": 120, "height": 120},
        },
        {
            "id": "face",
            "name": "face",
            "tags": ["face"],
            "image": {"path": "parts/face.png", "width": 60, "height": 70},
            "rect": {"left": 130, "top": 10, "width": 60, "height": 70},
        },
    ]
    prepared, report = prepare_compiler_layers(layers, tmp_path, tmp_path / ".sealed")
    assert report["thigh_extension_leaked_px"] == 0
    leg_out = next(r for r in prepared if r["id"] == "leg_l")
    # Inspect the top extended region outside the narrow waist (x >= 180 in canvas -> local x >= 40)
    with Image.open(tmp_path / leg_out["image"]["path"]) as im:
        extra_h = im.height - 200
        if extra_h > 0:
            # Pixels in the top strip past the narrow waist (local x=55, y=2) MUST be transparent
            assert im.getpixel((55, min(2, extra_h - 1)))[3] == 0


def test_polish_exported_physics3_damps_simulation_groups(tmp_path):
    import json

    from kinurig.engine.rigging.physics_polish import polish_exported_physics3

    phy_path = tmp_path / "character.physics3.json"
    phy_path.write_text(
        json.dumps(
            {
                "PhysicsSettings": [
                    {
                        "Id": "modifier:Silk:01",
                        "Output": [{"Destination": {"Id": "ParamSimSilk_1"}, "Scale": 274.7}],
                        "Vertices": [
                            {"Mobility": 1.0, "Delay": 1.0, "Acceleration": 1.0},
                            {"Mobility": 0.94, "Delay": 0.60, "Acceleration": 3.53},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res = polish_exported_physics3(phy_path)
    assert res["tuned"] == 1
    after = json.loads(phy_path.read_text(encoding="utf-8"))["PhysicsSettings"][0]
    assert after["Vertices"][1]["Mobility"] <= 0.80
    assert after["Vertices"][1]["Acceleration"] <= 0.88
    assert after["Vertices"][1]["Delay"] >= 0.85
    assert abs(after["Output"][0]["Scale"]) <= 55.0
