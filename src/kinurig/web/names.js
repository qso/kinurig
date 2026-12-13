// Human names are display-only. Retain the stable layer and Cubism IDs for
// selection, comparison and export. Localize common terms across character sets.
import { lang } from "./i18n.js";

const index = { en: 0, zh: 1, ja: 2 }[lang];
const local = (en, zh, ja) => [en, zh, ja][index];
function lexicon(table) {
  return new Map(
    table
      .trim()
      .split("\n")
      .map((line) => {
        const [key, ...names] = line.split("|");
        return [key, names[index]];
      }),
  );
}
const terms = lexicon(`
body|Body|身体|体
head|Head|头部|頭
hair|Hair|头发|髪
front|Front|前侧|前面
rear|Back|后侧|背面
back|Back|后侧|背面
front_hair|Front hair|前发|前髪
rear_hair|Back hair|后发|後ろ髪
outer|Outer|外侧|外側
locks|Locks|发束|毛束
arms|Arms|手臂|腕
arm|Arm|手臂|腕
arm_fore|Forearm|前臂|前腕
arm_hand|Hand and fingers|手掌与手指|手と指
hand|Hand|手掌|手
shoulders|Shoulders|肩部|肩
shoulder_base|Shoulder|肩部底层|肩のベース
shoulder_silk|Shoulder drape|披帛|肩掛け
legs|Legs|腿部|脚
leg|Leg|腿部|脚
foot|Foot|脚部|足
feet|Feet|双脚|両足
neck|Neck|颈部|首
clothes|Clothing|服装|衣装
bust|Chest|胸部|胸元
chest|Chest|胸部|胸元
waist|Waist|腰部|腰
lining|Lining|内衬|裏地
yoke|Yoke|肩颈裁片|ヨーク
shirt|Top|上衣|上着
shirt_yoke|Neckline|肩颈与领口|襟ぐり
shirt_bust|Bodice panel|胸衣主面|身頃
bodice_panel|Bodice panel|胸衣裁片|身頃パーツ
bodice_trim|Neckline trim|领缘|襟飾り
bodice_brooch|Brooch|胸针|ブローチ
lower_garment|Lower garment|下装|ボトムス
lower_garment_back|Back skirt|后裙|後ろスカート
skirt|Skirt|裙摆|スカート
petticoat|Petticoat|衬裙|ペチコート
skirt_petal|Skirt panel|裙片|スカートの布
outer_pleat|Outer pleat|外褶|外ひだ
train|Train|拖尾|トレーン
train_panel|Train panel|拖尾侧片|トレーンの布
sleeve|Sleeve|衣袖|袖
sleeve_silk|Sleeve drape|披帛|袖の布
sleeve_flounce|Sleeve frill|袖口褶边|袖のフリル
sleeve_bow|Sleeve bow|袖结|袖リボン
sleeve_upper|Upper sleeve|袖口上片|上袖
cuff_star|Star cuff pin|袖口星饰|袖の星飾り
pin|Pin|别针|ピン
bow|Bow|蝴蝶结|蝶結び
petal|Petal|花瓣|花びら
centre_petal|Center panel|中间裙片|中央の布
star_panel|Star panel|星纹裙片|星柄の布
outer_fold|Outer fold|外折片|外側の折り
front_wrap|Front wrap|前襟|前合わせ
chest_fan|Pleated panel|胸前扇褶|胸元のプリーツ
chest_star|Star clasp|胸前星扣|胸元の星飾り
belt_clasp|Belt clasp|腰扣|ベルトの留め具
collar_pin|Collar pin|领针|襟のピン
ribbon|Ribbon|飘带|リボン
tails|Tails|垂带|垂れ飾り
tail|Tail|尾部|しっぽ
tassel|Tassel|流苏|タッセル
waist_tassel|Waist tassel|腰间流苏|腰のタッセル
waist_streamer|Waist ribbon|腰间飘带|腰のリボン
costume_jewel|Jewel|服装宝石|衣装の宝石
accessories|Accessories|饰品|アクセサリー
accessory|Accessory|饰件|飾り
pendant|Pendant|吊坠|ペンダント
headwear|Headpiece|头饰|髪飾り
ornament|Ornament|发饰|髪飾り
halo|Halo|光环|光輪
wing|Wing|羽翼|羽
wings|Wings|羽翼|翼
ear|Ear|耳朵|耳
ears|Ears|双耳|両耳
earring|Earring|耳坠|イヤリング
ear_drop|Drop earring|垂坠耳饰|耳飾り
face|Face|脸部|顔
nose|Nose|鼻子|鼻
eye|Eye|眼睛|目
eyewhite|Sclera|眼白|白目
white|Sclera|眼白|白目
iris|Iris|虹膜|虹彩
pupil|Pupil|瞳孔|瞳孔
eyelash|Upper lashes|上睫毛|上まつ毛
eyelash_lower|Lower lashes|下睫毛|下まつ毛
lash|Lashes|睫毛|まつ毛
eyebrow|Eyebrow|眉毛|眉
brow|Brow|眉毛|眉
catchlight|Eye highlight|眼睛高光|瞳のハイライト
highlight|Highlight|高光|ハイライト
closed|Closed|闭合|閉じ
closed_eye|Closed eye|闭眼|閉じ目
mouth|Mouth|嘴部|口
mouth_open|Open mouth|张嘴口腔|開いた口
closed_lip|Closed lips|闭合唇线|閉じた唇
tongue|Tongue|舌头|舌
teeth|Teeth|牙齿|歯
upper_teeth|Upper teeth|上排牙齿|上の歯
expressions|Expressions|表情|表情
expr_blush|Blush|脸红|頬染め
expr_star_eyes|Star eyes|星星眼|星目
expr_heart_eyes|Heart eyes|爱心眼|ハート目
expr_tears|Tears|眼泪|涙
blush|Blush|脸红|頬染め
fringe|Fringe base|刘海主体|前髪ベース
bang|Bang|刘海发束|前髪の束
fore_sweep|Side bangs|脸侧刘海|横髪
temple_lock|Temple lock|鬓发|こめかみの髪
underhair|Back hair base|后发底层|後ろ髪ベース
back_wave|Wavy lock|后侧卷发|後ろのウェーブ
outer_hair|Outer hair|外侧长发|外側の髪
inner_arc|Inner curl|内卷发缕|内巻き
loop_wisp|Fine curl|细卷发缕|細い巻き髪
hook|Curled tip|卷曲发梢|巻いた毛先
curl_upper|Upper curl|上侧卷发|上の巻き髪
curl_loop|Curled lock|弧形卷发|カール
curl_low|Lower curl|下侧卷发|下の巻き髪
curl_light|Fine curl|细卷发|細いカール
nape|Nape hair|后颈发束|襟足
nape_wave|Nape curl|后颈卷发|襟足のカール
rear_strand|Back lock|后发发束|後ろの毛束
accent_lock|Accent lock|点缀发束|アクセントの髪
swing_fringe|Short strands|短发摆动|短い毛束の揺れ
swing_lock|Side locks|鬓发摆动|横髪の揺れ
swing_hair|Long hair|长发摆动|長髪の揺れ
swing_rear|Back hair|后发摆动|後ろ髪の揺れ
swing_ribbon|Ribbon sway|飘带摆动|リボンの揺れ
swing_sleeve|Sleeve sway|衣袖摆动|袖の揺れ
swing_petal|Panel sway|裙片摆动|布の揺れ
fitted_panel|Fitted panels|贴身衣片|体に沿う布
pinned_accessory|Pinned accessories|固定饰件|固定飾り
sewn_detail|Stitched details|缝制细节|縫い飾り
draped_cord|Hanging cord|垂绳|飾り紐
poses|Poses|手势|ポーズ
hand_fan|Hand fan|手持折扇|扇子
beckon|Beckon|招手|手招き
gilt|Gilt|金饰|金飾り
pleats|Pleats|褶皱|ひだ
left|Character left|角色左|キャラ左
right|Character right|角色右|キャラ右
upper|Upper|上部|上側
lower|Lower|下部|下側
side|Side|侧面|側面
top|Top|上衣|上着
bottom|Bottom|下装|ボトムス
open|Open|张开|開き
detail|Detail|细节|細部
`);

const playback = lexicon(`
studio_idle|Idle breathing|待机呼吸|待機・呼吸
studio_follow|Follow cursor|视线跟随|視線追従
idle|Idle|待机|待機
shy|Shy|害羞|照れ
head_tilt|Head tilt|歪头|首をかしげる
huff|Huff|气鼓鼓|むっとする
wave|Wave|挥手|手を振る
weight_shift|Weight shift|转移重心|重心移動
soft_knee_bend|Soft knee bend|轻轻屈膝|軽く膝を曲げる
sway|Sway|左右轻晃|左右に揺れる
smile|Smile|微笑|微笑み
sad|Sad|悲伤|悲しみ
angry|Angry|生气|怒り
surprised|Surprised|惊讶|驚き
sleepy|Sleepy|困倦|眠気
gloomy|Gloomy|阴沉|落ち込み
blush|Blush|脸红|頬染め
star_eyes|Star eyes|星星眼|星目
heart_eyes|Heart eyes|爱心眼|ハート目
tears|Tears|眼泪|涙
`);
const aliases = new Map(
  Object.entries({
    微笑: "smile",
    悲伤: "sad",
    生气: "angry",
    惊讶: "surprised",
    害羞: "shy",
    困倦: "sleepy",
    阴沉: "gloomy",
    脸红: "blush",
    星星眼: "star_eyes",
  }),
);
const key = (name) =>
  name
    .trim()
    .replace(/([a-z\d])([A-Z])/g, "$1_$2")
    .replace(/[ .-]+/g, "_")
    .toLowerCase();
export const clipName = (name) =>
  playback.get(aliases.get(name) ?? key(name.replace(/^character\./i, ""))) ??
  name;

const suffix = (name, part) => [name, part].filter(Boolean).join(" · ");
function translate(name, tags = []) {
  const bits = key(name).split("_");
  if (
    bits.length === 1 &&
    terms.has(bits[0]) &&
    !["tail", "closed"].includes(bits[0])
  )
    return terms.get(bits[0]);
  const sideIndex = bits.findIndex(
    (s) => s === "l" || s === "r" || s === "left" || s === "right",
  );
  const side =
    sideIndex >= 0
      ? terms.get(
          bits.splice(sideIndex, 1)[0].startsWith("l") ? "left" : "right",
        )
      : "";
  const section = bits.at(-1);
  const segment =
    ["mid", "tip", "root"].includes(section) && bits.length > 1
      ? bits.pop()
      : "";
  const number = /^\d+$/.test(bits.at(-1)) ? bits.pop() : "";
  let stem = bits.join("_");
  if (stem === "tail" && tags.includes("ribbon")) stem = "ribbon";
  if (stem === "closed" && tags.includes("eye")) stem = "closed_eye";
  const noun = terms.get(stem);
  if (!noun) return name;
  const segmentName = {
    mid: local("Middle", "中段", "中間"),
    tip: local("Tip", "末端", "先端"),
    root: local("Root", "根部", "根元"),
  }[segment];
  return suffix(suffix(noun + (number ? " " + number : ""), side), segmentName);
}
export const tagName = (term) => terms.get(key(term)) ?? term;
export function groupName(path) {
  const bits = path.split("/");
  const last = bits.at(-1);
  if (
    bits[0] === "Hair" &&
    bits.length === 2 &&
    ["Front", "Rear"].includes(last)
  )
    return terms.get(key(last) + "_hair");
  if (last === "SwingFringe" && bits.includes("Wings"))
    return local("Feather sway", "羽毛摆动", "羽の揺れ");
  if (last === "SwingRibbon" && bits.includes("Accessories"))
    return local("Pendant sway", "吊坠摆动", "ペンダントの揺れ");
  if (last === "SwingPetal" && bits.includes("Bow"))
    return local("Bow sway", "蝴蝶结摆动", "蝶結びの揺れ");
  return translate(last);
}
export function displayName(row) {
  const label = row.art_label?.trim();
  // An authored name is more precise than the generic production family.
  if (label && lang === "zh" && /[\u3400-\u9fff]/.test(label)) return label;
  if (row.control_profile === "scalp" && key(row.name) === "fringe")
    return local("Hair base", "发顶底色", "髪のベース");
  const fallback = translate(row.name, row.tags);
  if (fallback !== row.name || !label || label === row.id) return fallback;
  return label;
}
export function searchTerms(row) {
  return [
    displayName(row),
    translate(row.name, row.tags),
    row.art_label,
    row.parameter,
    row.id,
    row.name,
    row.group,
    ...row.tags,
    ...row.tags.map(tagName),
    ...row.group
      .split("/")
      .map((_, i, parts) => groupName(parts.slice(0, i + 1).join("/"))),
  ];
}
export function adjustment(row) {
  const kind = row.control_profile;
  if (kind === "glint")
    return local("Highlight position", "高光位置", "ハイライトの位置");
  if (kind === "pinned")
    return local("Tilt at attachment", "绕挂点旋转", "取り付け点の回転");
  if (kind === "fitted")
    return local("Vertical offset", "上下微调", "上下の微調整");
  if (kind === "sewn" || kind === "scalp")
    return local("Position adjustment", "位置微调", "位置の微調整");
  if (kind === "cord")
    return local("Cord position", "垂绳位置", "飾り紐の位置");
  if (
    row.tags?.includes("hair") &&
    ["long", "rear", "fringe", "lock"].includes(kind)
  )
    return local("Strand bend", "发束弯曲", "毛束の曲げ");
  if (["petal", "flounce", "ribbon", "fringe", "long"].includes(kind))
    return local("Drape adjustment", "摆动微调", "揺れの微調整");
  return local("Pose adjustment", "姿态微调", "姿勢の微調整");
}
export const technical = lexicon(`
structure|Structure|结构|構造
texture_size|Texture size|纹理尺寸|テクスチャサイズ
parameter_grid|Parameter grid|参数网格|パラメータ格子
blend_mode|Blend mode|混合模式|合成モード
dropped|Omitted|未导出|省略
approximated|Approximated|近似处理|近似処理
pass|Passed|通过|合格
review|Needs review|待复核|要確認
cubism|Cubism|Cubism|Cubism
web|Web|网页|ウェブ
vtube|VTube Studio|VTube Studio|VTube Studio
`);
