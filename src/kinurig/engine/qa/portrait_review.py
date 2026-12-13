"""Rehearse a close face through the packaged Cubism meshes and texture sheets."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw
from playwright.sync_api import Error as PlayerError
from playwright.sync_api import sync_playwright

from .native_motion import _open_player
from .visual_qa import qa_font

# The axes and UV ranges come from the live model, not its editable layout.
# A mesh UV extent includes its margin. It is NOT a measure of image detail.
_MEASURE = """
sheets => {
 const m=subject;
 const count=m.getParameterCount(), params=Array.from({length:count},(_,i)=>m.getParameterId(i).getString().s);
 const mouth=params.indexOf('ParamMouthOpenY');
 if (mouth<0) return {status:"not_applicable",reason:"no_open_axis"};
 stepFrame({frame:-30,view:"face",drive:{}});
 const canvas=document.querySelector('canvas');
 const meshes=[];
 for(let i=0;i<m.getDrawableCount();i++){
  const key=m.getDrawableId(i).getString().s;
  if(!/^ArtMesh(?:Irides|Eyelash|Nose|Face$|Mouth|Tooth|Tongue|FrontHair)/i.test(key))continue;
  const index=m.getDrawableTextureIndex(i),uv=m.getDrawableVertexUvs(i);
  let l=Infinity,r=-Infinity,b=Infinity,t=-Infinity;
  for(let j=0;j<uv.length;j+=2){
    l=Math.min(l,uv[j]);r=Math.max(r,uv[j]);b=Math.min(b,uv[j+1]);t=Math.max(t,uv[j+1]);
  }
  if(!uv.length || !sheets[index])continue;
  const [width,height]=sheets[index];
  meshes.push({id:key,sheet:index,texture_px:[Math.round((r-l)*width),Math.round((t-b)*height)],
    neutral_opacity:+m.getDrawableOpacity(i).toFixed(2)});
 }
 const lo=m.getParameterDefaultValue(mouth),hi=Math.min(1,m.getParameterMaximumValue(mouth));
 if(hi<=lo)return {status:'not_applicable',reason:'no_positive_opening'};
 const sequence=[[0,0,0,1,0],[.13,0,0,1,0],[.46,0,0,1,0],[1,0,0,1,0],[.64,21,.42,1,-.75],[.30,-21,-.42,0,.40]];
 const frames=[],values=[];
 for(const [amount,yaw,gaze,open,form]of sequence){
  const drive={ParamMouthOpenY:lo+amount*(hi-lo),ParamMouthForm:form,ParamAngleX:yaw,
    ParamEyeBallX:gaze,ParamEyeLOpen:open,ParamEyeROpen:open};
  for(let i=0;i<9;i++) stepFrame({frame:9*frames.length+i,drive});
  const crop=document.createElement("canvas");
  crop.width=canvas.width;crop.height=Math.round(canvas.width*.67);
  const ctx=crop.getContext('2d');
  ctx.fillStyle="#e8edef";ctx.fillRect(0,0,crop.width,crop.height);
  ctx.drawImage(canvas,0,Math.round((crop.height-canvas.height)*.5));
  frames.push(crop.toDataURL("image/png").split(",")[1]);
  values.push({requested:drive,actual:Object.fromEntries(Object.keys(drive).filter(k=>params.includes(k))
    .map(k=>[k,+m.getParameterValueByIndex(params.indexOf(k)).toFixed(4)]))});
 }
 return {status:'measured',values,frames,meshes,camera:canvas.dataset.headAnchor,
         eye_separation_px:+canvas.dataset.eyeSeparationPx || null};
}
"""


def _hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def photograph(folder, output):
    """One fixed eye-centered camera, six samples, using native face controls."""
    settings = json.loads((folder / "cubism-view.json").read_bytes())
    sheets = []
    for f in settings["textures"]:
        with Image.open(folder / f) as im:
            sheets.append(im.size)
    with sync_playwright() as pw:
        opts = {"args": ["--enable-unsafe-swiftshader"]}
        try:
            browser = pw.chromium.launch(channel="chrome", **opts)
        except PlayerError:
            browser = pw.chromium.launch(**opts)
        try:
            page = _open_player(browser, folder, 1024, track_surfaces=False)
            evidence = page.evaluate(_MEASURE, sheets)
        finally:
            browser.close()
    if evidence["status"] != "measured":
        return evidence
    titles = ["闭口", "轻启", "半开", "张开", "转头 · 压嘴角", "转头 · 眨眼"]
    images = [
        Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB") for s in evidence.pop("frames")
    ]
    w, h = images[0].size
    sheet = Image.new("RGB", (w * 3 + 8, (h + 54) * 2 + 4), "#f4f5fa")
    dr = ImageDraw.Draw(sheet)
    for i, (img, title, pose) in enumerate(zip(images, titles, evidence["values"], strict=True)):
        l, t = (i % 3) * (w + 4), (i // 3) * (h + 58)
        sheet.paste(img, (l, t + 54))
        dr.text((l + 15, t + 12), title, font=qa_font(22), fill="#302e4b")
        value = pose["actual"]["ParamMouthOpenY"]
        dr.text(
            (l + w - 16, t + 28), f"开口 {value:.2f}", font=qa_font(20), fill="#534a8a", anchor="rm"
        )
    sheet.save(output)
    evidence.update(
        moc_sha256=_hash(folder / settings["moc"]),
        textures=[
            {"size": list(size), "sha256": _hash(folder / f)}
            for f, size in zip(settings["textures"], sheets, strict=True)
        ],
        panel_px=[w, h],
        image_sha256=_hash(output),
    )
    return evidence


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("job", type=Path)
    arg.add_argument("out", type=Path)
    cmd = arg.parse_args()
    cmd.out.parent.mkdir(parents=True, exist_ok=True)
    record = photograph((cmd.job / "qa/native-view").resolve(), cmd.out)
    cmd.out.with_suffix(".json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
    print(record["status"], record.get("eye_separation_px"))
