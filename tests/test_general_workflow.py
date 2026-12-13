import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kinurig.engine.artprep.anatomy import hair_in_front_of_clothes
from kinurig.engine.artprep.part_plan import copy_plan, load_plan
from kinurig.engine.artprep.registered_cuts import _cut_mask
from kinurig.engine.config import QAConfig, load_config
from kinurig.engine.generation import has_isolated_border
from kinurig.engine.qa.report import evaluate
from kinurig.engine.qa.visual_qa import audit_layout


def test_transparent_corner_and_shoulders_at_frame_edge():
    im = Image.new("RGBA", (80, 100), "white")
    im.putpixel((0, 0), (0, 0, 0, 0))
    assert not has_isolated_border(im)
    im = Image.new("RGBA", (80, 100))
    im.paste((80, 90, 105, 255), (6, 10, 75, 100))
    assert has_isolated_border(im)


def test_ownership_of_a_length_crossing_the_shoulder():
    clothes = np.full((80, 90, 4), [72, 56, 150, 255], np.uint8)
    hair = np.zeros_like(clothes)
    hair[12:60, 15:26] = [26, 158, 116, 255]
    face = (30, 0, 70, 28)
    back, front = hair_in_front_of_clothes(hair, clothes, clothes, face)
    assert not front.any() and np.array_equal(back, hair)
    observed = clothes.copy()
    observed[hair[..., 3] > 0] = hair[hair[..., 3] > 0]
    back, front = hair_in_front_of_clothes(hair, observed, clothes, face)
    assert not back.any() and np.array_equal(front, hair)


def test_agent_mask_is_portable_and_keeps_the_hole(tmp_path):
    mask = Image.new("L", (30, 40))
    mask.paste(255, (5, 7, 24, 32))
    mask.paste(0, (10, 15, 20, 26))
    mask.save(tmp_path / "selection.png")
    cut = {"id": "braided_loop", "mask": "selection.png", "group": "SwingRibbon"}
    src = tmp_path / "source.json"
    export = tmp_path / "canonical.json"
    src.write_text(
        json.dumps(
            {
                "format": "live2d-part-plan",
                "version": 1,
                "coordinates": "parent-normalized",
                "parents": {"tunic": {"cuts": [cut]}},
            }
        )
    )
    copy_plan(src, export)
    (tmp_path / "selection.png").unlink()
    specs = load_plan(export, [{"id": "tunic", "image": {"width": 60, "height": 80}}])
    result = _cut_mask((80, 60), specs["tunic"]["cuts"][0])
    assert result[20, 15] == 255 and result[40, 30] == 0 and result[0, 0] == 0


def test_bad_plan_fails_before_creation(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"format":"invalid","parents":{}}')
    with pytest.raises(ValueError, match="格式"):
        copy_plan(bad, tmp_path / "valid.json")
    assert not (tmp_path / "valid.json").exists()


def test_private_workspace_and_required_detail_are_not_overridden_by_adjacent_files(
    tmp_path, monkeypatch
):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/pipeline.local.yaml").write_text("routing:\n  portrait_detail: off\n")
    monkeypatch.setenv("KINURIG_HOME", str(tmp_path / "user-data"))
    monkeypatch.chdir(tmp_path)
    cfg = load_config()
    assert Path(cfg.project.outputs_dir) == tmp_path / "user-data/jobs"
    assert cfg.routing.portrait_detail == "required"


def test_restack_intersects_layers_crossing_canvas(tmp_path):
    ref = Image.new("RGBA", (8, 8))
    ref.paste((20, 70, 80, 255), (0, 0, 4, 4))
    ref.save(tmp_path / "ref.png")
    Image.new("RGBA", (6, 6), (20, 70, 80, 255)).save(tmp_path / "ink.png")
    manifest = {"canvas": {"width": 8, "height": 8}, "layers": []}
    for key, file, ref_layer, x, y, size in [
        ("ref", "ref.png", True, 0, 0, 8),
        ("face", "ink.png", False, -2, -2, 6),
        ("hidden", "ink.png", False, 30, 20, 6),
    ]:
        manifest["layers"].append(
            {
                "id": key,
                "name": key,
                "tags": ["face"],
                "reference": ref_layer,
                "image": {"path": file, "width": size, "height": size},
                "rect": {"left": x, "top": y, "width": size, "height": size},
            }
        )
    path = tmp_path / "layout.json"
    path.write_text(json.dumps(manifest))
    result = audit_layout(path, tmp_path, 90)
    assert result["restack_foreground_match_pct"] == 100 and "hidden" in result["occluded_at_rest"]


def test_gate_reports_simultaneous_failures_and_skipped_required_checks():
    r = {
        "meets_restack_threshold": False,
        "visible_region_match": {"mouth": {"visible_pixels": 80, "match_pct": 42}},
        "duplicate_paint": {"status": "review"},
        "eye_spacing": {"status": "review"},
        "part_isolation": {"status": "not_measured"},
        "magenta_leak_test": {"status": "not_measured"},
    }
    issues = evaluate(r, QAConfig(), web=True, controls=[{"layer": "fringe"}])
    assert len(issues) == 7
    assert any("组合头姿" in issue for issue in issues)


def test_reference_frame_must_not_be_a_vacuous_match(tmp_path, monkeypatch):
    from kinurig.engine.qa import review
    from kinurig.engine.qa.review import render_review

    # If the same runtime is selected twice, there is no valid before/after comparison.
    monkeypatch.setattr(
        review, "_record", lambda *_: ({}, {}, {"model_sha256": "same", "poses": {}})
    )
    with pytest.raises(ValueError, match="相同"):
        render_review(tmp_path, 8, previous=tmp_path)


def test_required_motion_is_counted_by_distinct_axis():
    from kinurig.engine.qa.report import control_requirements

    controls = [
        {"layer": "braid_l", "profile": "long", "parameter": "shared"},
        {"layer": "braid_r", "profile": "long", "parameter": "shared"},
    ]
    rows = control_requirements(["profile:long", "profile:long", "layer:dress_pin"], controls)
    assert [(r["required"], r["matched"]) for r in rows] == [(2, 1), (1, 0)]
