"""Record the shipped Cubism model with fixed-step physics and the real Studio renderer."""

import argparse
import base64
import fnmatch
import hashlib
import json
import math
import mimetypes
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlparse

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from ..config import load_config
from ..cubism_view.importer import VIEW_FILES
from ..cubism_view.runtime import ASSETS
from ..pipeline import TARGETS, job_lock, read_job, write_delivery, write_json
from ..rigging.stance_projection import bend_parameters
from . import binding_review, cursor_motion, hanging_motion
from .native_comparison import _native_folder


def _drive(t, stance=None):
    def ease(start, duration):
        return (1 - math.cos(math.pi * min(1, max(0, (t - start) / duration)))) / 2

    def yaw(delay):
        return ease(0.65 + delay, 0.34) - 2 * ease(1.85 + delay, 0.55) + ease(3 + delay, 0.30)

    blink = sum(ease(s, 0.08) - ease(s + 0.12, 0.11) for s in (1.45, 3.14, 5.65, 7.62))
    raise_arm = ease(5.7, 0.52) - ease(6.7, 0.56)
    values = {
        "ParamAngleX": 28 * yaw(0),
        "ParamBodyAngleX": 7 * yaw(0.08),
        "ParamBodyAngleZ": 1.5 * yaw(0.08),
        "ParamSkelWeight": 0.13 * yaw(0.15),
        "ParamEyeLOpen": 1 - blink,
        "ParamEyeROpen": 1 - blink,
        "ParamEyeBallX": 0.35 * yaw(-0.05),
        "ParamSkelCrouch": 0.075 * (ease(4.2, 0.3) - ease(4.66, 0.24)),
        "ParamArmLA": 27 * raise_arm,
        "ParamArmLB": (16 + 5 * math.sin(14 * t)) * raise_arm,
        "ParamMouthOpenY": 0.76
        * sum(ease(s, 0.10) - ease(s + 0.14, 0.13) for s in (1.03, 2.56, 6.15, 6.55, 7.32)),
        "ParamAngleY": -13 * ease(7.4, 0.34) + 25 * ease(7.93, 0.4) - 12 * ease(8.52, 0.36),
        "ParamBreath": 0.5 - 0.5 * math.cos(2 * math.pi * t / 3.2),
    }

    if stance:
        phase = ease(4.2, 0.3) - ease(4.66, 0.24)
        for key, value in bend_parameters(stance, phase).items():
            values[key] = value + (values[key] if key == "ParamAngleY" else 0)
    return values


# The hook exists only in the recorder's offline page. Access the renderer before
# its WebGL drawing buffer is discarded, without changing the exported player.
_CAPTURE = """
const make = CubismStudioSDK.CubismMoc.prototype.createModel;
CubismStudioSDK.CubismMoc.prototype.createModel = function(...args){
  const instance = make.apply(this, args);
  window.subject ??= instance;
  return instance;
};
let n=0, pending=new Map();
window.requestAnimationFrame=fn=>{pending.set(++n,fn);return n};
window.cancelAnimationFrame=i=>pending.delete(i);
const send=data=>dispatchEvent(new MessageEvent("message",
  {source:window, data:{type:"cubism-control", ...data}}));
window.stepFrame=({frame,drive,view,save})=>{
  if(view){
    send({kind:"tracking",value:false}); send({kind:"hold",value:true});
    send({kind:"frame",id:view});
    window.axes = Array.from({length:subject.getParameterCount()},(_,i)=>
      [subject.getParameterId(i).getString().s,i]).filter(([id])=>
        Object.hasOwn(drive,id) || /^Param(?:Body)?Angle[XYZ]$/.test(id) ||
        /bust|breast|chest|skirt|ribbon|hem|silk|pendant|bloom|drapelift|crownlift|hairflow|hairends|locklift|ParamLocks|ParamLeaf|ParamTape|ParamPleat/i.test(id));
    window.output=document.createElement("canvas");
  }
  for (const [id,value] of Object.entries(drive)) send({kind:"parameter",id,value});
  const queue=[...pending.values()];pending.clear();
  if(!queue.length)throw Error("No Cubism frame scheduled");
  for(const fn of queue)fn(5000+frame*(1000/60));
  const canvas=document.querySelector('canvas');
  if(canvas.dataset.ready!=="yes")throw Error("No Cubism frame rendered");
  if(frame>=0)window.sampleBindings?.();
  const actual=Object.fromEntries(axes.map(([id,i])=>[id,+subject.getParameterValueByIndex(i).toFixed(5)]));
  if(!save)return {actual};
  const ctx=output.getContext("2d");
  output.width=canvas.width;output.height=canvas.height;
  ctx.fillStyle="#e6edf0";ctx.fillRect(0,0,canvas.width,canvas.height);ctx.drawImage(canvas,0,0);
  const overlay=document.querySelector("canvas.mesh-overlay");
  if(overlay && !overlay.hidden)ctx.drawImage(overlay,0,0);
  return {image:output.toDataURL("image/jpeg",.97).split(",")[1],actual};
};
"""


def _influence(page, rows):
    """Reapply recorded spring extrema alone at rest. Nothing here drives the video."""
    peaks = {
        key: max((row[key] for row in rows), key=abs)
        for key in rows[0]
        if key
        in {
            "ParamBustX",
            "ParamBustY",
            "ParamBustSpread",
            "ParamPendantArc",
            "ParamDrapeLift",
            "ParamLocksTips",
            "ParamLocksFork",
            "ParamCrownLift",
            "ParamBloomTurn",
        }
        or key.startswith(("ParamHem", "ParamSilkTip", "ParamLeaf", "ParamTape", "ParamPleat"))
    }
    return page.evaluate(
        """peaks=>{
          const m=window.subject, ppu=m.getPixelsPerUnit();
          for(let i=0;i<m.getParameterCount();i++)
            m.setParameterValueByIndex(i,m.getParameterDefaultValue(i));
          m.update();
          const rest=Array.from({length:m.getDrawableCount()},(_,i)=>
            m.getDrawableOpacity(i)>.035 && m.getDrawableDynamicFlagIsVisible(i)
              ?m.getDrawableVertexPositions(i).slice():null);
          const report={};
          for (const [key,i] of axes){
            if(!Object.hasOwn(peaks,key))continue;
            m.setParameterValueByIndex(i,peaks[key]);
            m.update();
            const moved={};
            for(const [index,base] of rest.entries()){
              if(!base)continue;
              const pos=m.getDrawableVertexPositions(index);
              let max=0;
              for(let j=0;j<pos.length;j+=2)
                max=Math.max(max, Math.hypot(pos[j]-base[j],pos[j+1]-base[j+1])*ppu);
              if(max>.001)moved[m.getDrawableId(index).getString().s]=+max.toFixed(4);
            }
            report[key]={peak:peaks[key],max_vertex_shift_in_model_px:moved};
            m.setParameterValueByIndex(i,m.getParameterDefaultValue(i));
          }
          return report;
        }""",
        peaks,
    )


def _mapped_angles(values, mapping):
    """Exercise the VTS angle mapping with a repeatable synthetic face signal."""
    x = values["ParamAngleX"] / 28
    signals = {"FaceAngleX": x, "FaceAngleY": -0.34 * x, "FaceAngleZ": 0.32 * x}
    for row in mapping:
        start, end = row["output"]
        fraction = (1 + signals[row["input"]]) / 2
        values[row["id"]] = start + (end - start) * fraction


def _open_player(browser, folder, height, *, track_surfaces, measure_reveal=False):
    """Load the packaged viewer, with a local frame clock for repeatable playback."""
    page = browser.new_page(
        viewport={"width": height * 3 // 4, "height": height}, device_scale_factor=1
    )

    def serve(route):
        name = unquote(urlparse(route.request.url).path).lstrip("/")
        base = ASSETS if name in VIEW_FILES else folder
        path = (base / name).resolve()
        if not path.is_relative_to(base.resolve()) or not path.is_file():
            return route.fulfill(status=404)
        if name == "viewer.js":
            script = path.read_text()
            if measure_reveal:
                script = script.replace(
                    "structure.paint(m);",
                    "structure.paint(m);window.projection=m;"
                    "window.drawSelection??=selection=>{structure.select(selection);draw();};"
                    "window.startProbe??=id=>structure.exposure(id,draw);",
                )
            return route.fulfill(
                body=_CAPTURE + "\n" + (cursor_motion.HOOK if track_surfaces else "") + script,
                content_type="text/javascript",
            )
        return route.fulfill(
            path=path, content_type=mimetypes.guess_type(name)[0] or "application/octet-stream"
        )

    page.on("pageerror", lambda e: print(e, flush=True))
    page.route("http://cubism.local/**", serve)
    page.goto("http://cubism.local/index.html")
    page.wait_for_function("()=>!!window.subject && pending.size>0", polling=100, timeout=90000)
    return page


def _named(catalog, kind, name):
    if not name:
        return None
    found = [x for x in catalog[kind] if name in (x["id"], x["name"])]
    if len(found) != 1:
        available = "、".join(f"{x['name']} ({x['id']})" for x in catalog[kind])
        raise ValueError(f"找不到唯一的 {name}。可选项为 {available}")
    return found[0]


def _play(page, clip=None, expression=None):
    """Start through the same messages as the workbench. No parameter overrides."""
    page.evaluate(
        """([clip, expression])=>{
        if(clip) {
          send({kind:"hold", value:false});
          send({kind:"clip", id:clip});
        }
        if(expression)send({kind:"expression", id:expression});
    }""",
        [clip and clip["id"], expression and expression["id"]],
    )


def _record(
    browser,
    folder,
    out,
    view,
    height,
    fps,
    *,
    turn_only=False,
    mapped_turn=False,
    orbit=False,
    solo=(),
    sway=False,
    pitch_sweep=False,
    wire=False,
    hide=(),
    focus_mesh=None,
    measure_reveal=False,
    strands=(),
    shadow_pairs=(),
    clip=None,
    expression=None,
):
    cursor_run = orbit or sway or pitch_sweep
    catalog = json.loads((folder / "cubism-view.json").read_bytes())
    clip = _named(catalog, "clips", clip)
    expression = _named(catalog, "expressions", expression)
    if clip and (cursor_run or turn_only or mapped_turn):
        raise ValueError("请选择录制原生动作或合成输入中的一种")
    track_surfaces = (
        bool(clip)
        or cursor_run
        or (bool(catalog.get("bindingReview")) and not (solo or hide or focus_mesh))
    )
    hanging = hanging_motion.options(catalog, strands, shadow_pairs)
    follow = sway and not (hide or solo) and any(hanging.values())
    mapping = []
    if mapped_turn:
        turn_only = True
        mapping = [
            row
            for row in catalog.get("inputs", [])
            if row["input"] in {"FaceAngleX", "FaceAngleY", "FaceAngleZ"}
            and row["id"].startswith(("ParamAngle", "ParamBodyAngle"))
        ]
        if not any(row["id"] == "ParamAngleX" for row in mapping):
            raise ValueError("缺少 VTS 左右转头映射")
    page = _open_player(
        browser, folder, height, track_surfaces=track_surfaces, measure_reveal=measure_reveal
    )
    isolated = []
    if hide and solo:
        raise ValueError("隐藏与单独显示不能同时使用")
    if wire and not solo:
        raise ValueError("放大网格录像需通过 --solo 指定网格")
    if solo or hide or focus_mesh:
        mesh_ids = page.evaluate("""()=>Array.from({length:subject.getDrawableCount()},
            (_,i)=>subject.getDrawableId(i).getString().s)""")
        if focus_mesh and focus_mesh not in mesh_ids:
            raise ValueError(f"找不到取景网格 {focus_mesh}")
        for pattern in solo or hide or ():
            matches = fnmatch.filter(mesh_ids, pattern)
            if not matches:
                raise ValueError(f"找不到匹配的绘制网格 {pattern}")
            isolated.extend(name for name in matches if name not in isolated)
        page.evaluate(
            "value=>send({kind:'structure',value})",
            {
                "indices": [mesh_ids.index(k) for k in isolated],
                "wire": wire,
                "mode": "hide" if hide else "solo",
            },
        )
    binding = catalog.get("bindingReview") if not (isolated or focus_mesh) else None
    if binding:
        page.evaluate(binding_review.INSTALL, binding)
    rows = []
    # A commercial reference may lack our skeleton. Use only common face and
    # torso inputs for the paired turn, with no weight shift from the legs.
    segments = {"turn": [0.65, 3.55]}
    if not turn_only:
        segments.update(crouch=[4.2, 4.9], wave=[5.7, 7.26], pitch=[7.4, 8.88])
    stance = catalog.get("stance") if not turn_only else None
    drive = set(_drive(0, stance))
    if turn_only:
        drive = {key for key in drive if not key.startswith(("ParamSkel", "ParamArm"))}
    if mapping:
        drive = {key for key in drive if not key.startswith(("ParamAngle", "ParamBodyAngle"))}
        drive.update(row["id"] for row in mapping)
    if cursor_run:
        segments = {"pitch": [0, 2], "orbit": [2.5, 5.5], "settle": [5.85, 7.5]}
        if sway:
            segments = {"sway": [0, 3.2], "settle": [3.2, 5.0]}
        trajectory = cursor_motion.sway_at if sway else cursor_motion.cursor_at
        if pitch_sweep:
            trajectory = cursor_motion.pitch_at
            segments = {"pitch_sweep": [0, 12], "active": [[0, 3], [4, 7], [8, 11]]}
        drive = set()
        measured = None
    if clip:
        segments = {"preset": [0, clip["seconds"]]}
        drive = set()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "render.mp4"
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "image2pipe",
                "-framerate",
                str(fps),
                "-vcodec",
                "mjpeg",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "15",
                "-preset",
                "fast",
                "-movflags",
                "+faststart",
                str(dest),
            ],
            stdin=subprocess.PIPE,
        )
        try:
            frames = 300 if sway else 450 if orbit else 240 if turn_only else 576
            if clip:
                frames = math.ceil(clip["seconds"] * 60) + 36
                segments["settle"] = [clip["seconds"], frames / 60]
            for frame in range(-60, 720 if pitch_sweep else frames):
                if (wire or focus_mesh) and frame == 0:
                    page.evaluate("id=>send({kind:'frame-mesh',id})", focus_mesh or isolated)
                if cursor_run and frame > -60:
                    if frame == -59:
                        page.evaluate("()=>send({kind:'tracking',value:true})")
                    if frame == 0:
                        measured = page.evaluate("sway=>inspectModel(sway)", sway)
                        if follow:
                            page.evaluate(hanging_motion.INSTALL, hanging)
                        measured["samples"] = []
                    page.evaluate("([x,y])=>moveCursor(x,y)", trajectory(frame / 60))
                elif track_surfaces and frame == 0:
                    page.evaluate("()=>{inspectModel()}")
                if frame == 0 and (clip or expression):
                    _play(page, clip, expression)
                if clip and frame == 0:
                    page.evaluate(
                        "()=>{window.axes=Array.from({length:subject.getParameterCount()},(_,i)=>[subject.getParameterId(i).getString().s,i])}"
                    )
                values = {} if clip else _drive(max(0, frame / 60), stance)
                if mapping:
                    _mapped_angles(values, mapping)
                values = {k: v for k, v in values.items() if k in drive}
                data = page.evaluate(
                    "p=>stepFrame(p)",
                    {
                        "frame": frame,
                        "view": view if frame == -60 else None,
                        "drive": values,
                        "save": frame >= 0 and frame % (60 // fps) == 0,
                    },
                )
                if frame < 0:
                    continue
                if measure_reveal and frame % 4 == 0:
                    if frame == 0:
                        page.evaluate("id=>{window.probe=startProbe(id)}", focus_mesh)
                    page.evaluate("f=>probe.sample(f,projection)", frame)
                if cursor_run:
                    measured["samples"].append(page.evaluate("measure()"))
                elif track_surfaces:
                    page.evaluate("sampleTriangles()")
                rows.append(data["actual"])
                if "image" in data:
                    proc.stdin.write(base64.b64decode(data["image"]))
            if track_surfaces:
                triangle_motion = page.evaluate("meshReport()")
                if follow:
                    attachment_tracks = page.evaluate("hangingSamples()")
            if measure_reveal:
                reveal = page.evaluate("probe.report()")
            influence = _influence(page, rows)
            if binding:
                joints = binding_review.summarize(
                    binding,
                    page.evaluate("reviewBindings()"),
                    [folder / f for f in catalog["textures"]],
                )
            if pitch_sweep:
                grid = page.evaluate(cursor_motion.LIFT_GRID)
        finally:
            proc.stdin.close()
            status = proc.wait()
            page.close()
        if status:
            raise RuntimeError(f"ffmpeg exited with {status}")
        dest.replace(out)
    hashes = {
        k: hashlib.sha256((folder / catalog[k]).read_bytes()).hexdigest()
        for k in ("moc", "physics")
        if catalog.get(k)
    }
    meta = {
        "view": view,
        "solo": isolated if solo else [],
        "hide": isolated if hide else [],
        "focus_mesh": focus_mesh,
        "wire": wire,
        "synthetic_angle_mapping": mapping,
        "displayed_texture_sha256": [
            hashlib.sha256((folder / file).read_bytes()).hexdigest() for file in catalog["textures"]
        ],
        "video_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "sha256": hashes,
        "fps": fps,
        "physics_hz": 60,
        "unsupported_inputs": sorted(drive - rows[0].keys()),
        "isolated_peak_in_neutral_pose": influence,
        "segments_s": segments,
        "parameters": rows,
    }
    if clip:
        meta["preset"] = {
            **clip,
            "sha256": hashlib.sha256((folder / clip["path"]).read_bytes()).hexdigest(),
        }
    if expression:
        meta["expression"] = expression
    if binding:
        meta["binding_review"] = joints
    if track_surfaces and not cursor_run:
        meta["triangle_motion"] = triangle_motion
    if cursor_run:
        summarize = cursor_motion.summarize_sway if sway else cursor_motion.summarize
        if pitch_sweep:
            summarize = cursor_motion.summarize_pitch
        meta["cursor"] = summarize(measured)
        # Cursor targets and the resulting head and torso angles are separate
        # evidence. Record every simulation tick even for a lower video fps.
        meta["cursor"]["input_xy"] = [trajectory(i / 60) for i in range(len(rows))]
        meta["cursor"]["triangle_motion"] = triangle_motion
        if follow:
            meta["cursor"]["hanging"] = hanging_motion.summarize(attachment_tracks)
        if pitch_sweep:
            meta["cursor"]["lift_grid"] = grid
        meta["cursor"]["tracking"] = catalog.get("tracking", {})
        meta["cursor"]["coordinated"] = catalog.get("coordinatedMotion", False)
    if measure_reveal:
        image = out.with_name(out.stem + "-reveal.png")
        png = base64.b64decode(reveal.pop("heatmap"))
        image.write_bytes(png)
        reveal.update(
            sample_hz=15, heatmap=image.name, heatmap_sha256=hashlib.sha256(png).hexdigest()
        )
        meta["reveal"] = reveal
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False))
    print(out, meta["unsupported_inputs"], flush=True)


def publish_motion(root: Path, out: Path):
    """Attach only a recording of this delivery to its Studio review menu."""
    from ..cubism_view.importer import _asset, _find_settings

    review = json.loads(out.with_suffix(".json").read_bytes())
    if review.get("preset") or review.get("expression"):
        raise ValueError("独立表演录像不能覆盖常规运动审片")
    if review.get("solo") or review.get("hide") or review.get("focus_mesh"):
        raise ValueError("局部审片录像不能作为全模型实拍发布")
    label = {
        "model": "转身与屈膝",
        "half": "上身回摆",
        "head": "转脸与口型",
        "face": "五官与口型特写",
    }[review["view"]]
    name = review["view"]
    if (
        "pitch_sweep" in review["segments_s"]
        and review.get("cursor", {}).get("status") == "measured"
    ):
        name, label = "pitch-sweep", "纵向跟随"
    elif "sway" in review["segments_s"] and review.get("cursor", {}).get("status") == "measured":
        name, label = "sway", "左右跟随"
    elif review.get("cursor", {}).get("status") == "measured":
        name, label = "orbit", "环形跟随"
    elif review.get("synthetic_angle_mapping"):
        name, label = "turn", "大幅转身"
    elif "wave" not in review["segments_s"]:
        raise ValueError("请用完整动作录像发布，单独对照保存在审片目录")
    with job_lock(root):
        job = read_job(root)
        settings = _find_settings(root / TARGETS["vtube"])
        refs = json.loads(settings.read_text(encoding="utf-8-sig"))["FileReferences"]
        actual = {}
        for asset_key, ext in (("Moc", ".moc3"), ("Physics", ".physics3.json")):
            if refs.get(asset_key):
                file = _asset(settings.parent, refs[asset_key], ext)
                actual[asset_key.lower()] = hashlib.sha256(file.read_bytes()).hexdigest()
        if actual != review["sha256"]:
            raise ValueError("录像与当前模型或物理文件不一致，请重新录制")
        if binding_review.plan(job.get("rig_features", {})):
            evidence = review.get("binding_review", {})
            if not evidence or evidence.get("frames") != len(review["parameters"]):
                raise ValueError("需要从当前原生模型重录分组和接缝数据")
            if evidence["issues"]:
                raise ValueError(" · ".join(evidence["issues"]))
        materials = job.get("rig_features", {}).get("material_motion", {})
        flow_mesh = set(materials.get("follow_through", {}).get("mesh_flow", {}))
        flow_mesh.update(materials.get("follow_through", {}).get("local_response", {}))
        flow_mesh.update(materials.get("articulated", {}))
        flow_mesh.update(materials.get("streamers", {}))
        flow_mesh.update(materials.get("anatomy", {}))
        flow_mesh.update(job.get("rig_features", {}).get("bust_physics", {}).get("surfaces", {}))
        if flow_mesh and (name in {"pitch-sweep", "sway", "orbit"} or review.get("binding_review")):
            study = review.get("cursor", review).get("triangle_motion", {})
            if not study.get("sample_count") or study["sample_count"] != len(review["parameters"]):
                raise ValueError("缺少完整的网格运动记录，请重新录制")
            for mesh in flow_mesh:
                data = study["meshes"].get(mesh)
                if not data or not data["tested"]:
                    raise ValueError(f"{mesh} 没有可核验的网格运动记录")
                if data["flip_frames"]:
                    raise ValueError(
                        f"{mesh} 从第 {data['first_flip'] + 1} 个采样开始出现翻面或塌陷"
                    )
        if name == "orbit":
            from .rear_motion import rear_response

            flow = job.get("rig_features", {}).get("material_motion", {}).get("rear_flow", {})
            parents = [k for k, v in flow.items() if v["role"] == "mantle" and v.get("label")]
            if len(parents) >= 2:
                review["cursor"]["rear_motion"] = rear_response(
                    review, job["part_controls"], parents
                )
        view = root / "qa/native-view"
        if (view / "cubism-view.json").exists():
            catalog = json.loads((view / "cubism-view.json").read_bytes())
            if review["displayed_texture_sha256"] != [
                hashlib.sha256(_asset(view, file, ".png").read_bytes()).hexdigest()
                for file in catalog["textures"]
            ]:
                raise ValueError("录像与工作台贴图不一致，请同步原生预览并重新录制")
            if any(
                row not in catalog.get("inputs", [])
                for row in review.get("synthetic_angle_mapping", [])
            ):
                raise ValueError("录像与直播角度映射不一致，请重新录制")
        destination = root / "qa" / ("native-" + name + ".mp4")
        destination.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            copy = Path(tmp) / "render.mp4"
            shutil.copyfile(out, copy)
            if hashlib.sha256(copy.read_bytes()).hexdigest() != review["video_sha256"]:
                raise ValueError("录像已改变，无法与参数记录对应")
            copy.replace(destination)
        write_json(destination.with_suffix(".json"), review)
        job["artifacts"][label + "姿势实拍"] = str(destination.relative_to(root))
        job["artifacts"][label + "参数记录"] = str(
            destination.with_suffix(".json").relative_to(root)
        )
        write_json(root / "job.json", job)
        write_delivery(root, job)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--view", choices=["model", "half", "head", "face"], default="model")
    cli.add_argument("--height", type=int, default=1440)
    cli.add_argument("--fps", type=int, choices=[15, 30, 60], default=30)
    visibility = cli.add_mutually_exclusive_group()
    visibility.add_argument(
        "--solo", action="append", help="仅显示匹配的网格 ID，可用通配符或重复传入"
    )
    visibility.add_argument("--hide", action="append", help="移开指定前景，可用通配符或重复传入")
    cli.add_argument("--focus-mesh", help="按指定网格中性位置固定取景，方便对照底画")
    cli.add_argument("--wire", action="store_true", help="放大所选 --solo 网格，叠加实际连边与顶点")
    turns = cli.add_mutually_exclusive_group()
    turns.add_argument("--clip", help="按工作台动作原名或 ID 实播导出的 motion3，保留 0.6 秒回稳")
    cli.add_argument("--expression", help="同时播放工作台指定的表情名或 ID")
    turns.add_argument(
        "--turn-only", action="store_true", help="仅录制 4 秒通用头身输入，便于配对审片"
    )
    turns.add_argument(
        "--orbit", action="store_true", help="记录上下跟随、绕圈和回摆，按可见网格统计运动"
    )
    turns.add_argument("--mapped-turn", action="store_true", help="用合成信号覆盖 VTS 转头映射两端")
    turns.add_argument("--sway", action="store_true", help="左右跟随两次并停手，记录分段横向位移")
    turns.add_argument(
        "--pitch-sweep", action="store_true", help="三档上下往返，检查触顶与分段起落"
    )
    cli.add_argument("--measure-reveal", action="store_true", help="跟踪底层被遮挡区域的动态露出")
    cli.add_argument(
        "--strand", action="append", help="沿纵向挂件测量九个截面，同一条的多段网格用逗号分隔"
    )
    cli.add_argument(
        "--shadow-pair", action="append", help="测量投影跟随，传入用逗号分隔的原件与影子 ID"
    )
    cli.add_argument("--publish", action="store_true", help="将录像和参数记录加到工作台")
    args = cli.parse_args()
    if args.strand or args.shadow_pair:
        if not args.sway or args.hide or args.solo:
            cli.error("挂件测量需要 --sway 并保留全部前景")
        if any(len(s.split(",")) != 2 for s in args.shadow_pair or ()):
            cli.error("--shadow-pair 需要两个网格 ID")
    if args.measure_reveal and (not args.focus_mesh or args.hide or args.solo):
        cli.error("--measure-reveal 需要 --focus-mesh 指定底层，并保留全部前景")
    if args.wire and not args.solo:
        cli.error("--wire 需要 --solo 指定网格")
    if args.publish and (
        args.turn_only or args.solo or args.hide or args.focus_mesh or args.clip or args.expression
    ):
        cli.error("配对用录像请保存在独立审片目录")
    if args.height < 240 or args.height % 8 or args.out.suffix != ".mp4":
        cli.error("Use a height divisible by 8, at least 240, and an .mp4 destination")
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        folder = _native_folder(load_config(), args.job.resolve(), Path(tmp))
        options = {"args": ["--enable-unsafe-swiftshader"]}
        try:
            browser = pw.chromium.launch(channel="chrome", **options)
        except PlaywrightError:
            browser = pw.chromium.launch(**options)
        try:
            _record(
                browser,
                folder,
                args.out,
                args.view,
                args.height,
                args.fps,
                clip=args.clip,
                expression=args.expression,
                turn_only=args.turn_only,
                mapped_turn=args.mapped_turn,
                orbit=args.orbit,
                sway=args.sway,
                pitch_sweep=args.pitch_sweep,
                solo=args.solo,
                hide=args.hide,
                focus_mesh=args.focus_mesh,
                measure_reveal=args.measure_reveal,
                strands=args.strand,
                shadow_pairs=args.shadow_pair,
                wire=args.wire,
            )
        finally:
            browser.close()
    if args.publish:
        publish_motion(args.job.resolve(), args.out)


if __name__ == "__main__":
    main()
