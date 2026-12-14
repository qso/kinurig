// Each row is a single string in English, simplified Chinese and Japanese.
const phrases = `
welcome|Import your illustration or a prepared layout. Review layers and meshes, then compare revisions before signing off.|导入立绘或现成分层，逐层检查网格和动态，比较修改前后的版本，再确认交付。|立ち絵や分割済みデータを取り込み、パーツとメッシュを確認してから、変更前後を比較できます。
new|New model|新建模型|新規モデル
model|Model|模型|モデル
models|Models|模型库|モデル一覧
settings|Setup|运行设置|環境設定
language|Language|语言|言語
export|Export|导出|書き出し
layers|Layers|图层|レイヤー
parts|Parts|部件|パーツ
search|Find a layer or ID|搜索部件或参数 ID|パーツ・ID を検索
collapse|Fold or expand all|全部折叠或展开|すべて開閉
visible|Show or hide|显示或隐藏|表示切替
showAll|Show all|全部显示|すべて表示
all|All layers|所有图层|全レイヤー
solo|Isolate|单独查看|単独表示
fit|Fit to view|适应窗口|全体表示
zoomIn|Zoom in|放大|拡大
zoomOut|Zoom out|缩小|縮小
pan|Pan|平移画布|移動
pick|Select layer|点选图层|レイヤーを選択
mesh|Mesh|网格|メッシュ
motion|Motion|试动|動作
compare|Compare|版本对比|比較
compareWith|Compare with|对比版本|比較対象
wipe|Before and after|拖动对比|比較位置
added|Added|新增|追加
removed|Removed|移除|削除
changed|Changed|变更|変更
unchanged|Unchanged|未变|変更なし
same|No layer changes|图层内容一致|レイヤー変更なし
properties|Inspector|属性|プロパティ
review|Review|审阅|レビュー
history|History|版本|履歴
stage|Artboard|画布|アートボード
background|Cycle backdrop|切换底色|背景切替
wire|Show mesh|显示网格|メッシュ表示
edges|Boundary|边界点|境界点
inner|Interior|内部点|内部点
triangles|Triangles|三角面|三角形
geometry|Mesh topology|网格结构|トポロジー
measured|Compiled mesh|来自绑定结果|出力メッシュ
plan|Planning sketch|规划预览|分割案
sourceMesh|Only matched meshes from a compiled revision are shown.|仅显示绑定后与原图层明确对应的实测网格。|バインド後に元レイヤーと一致したメッシュのみ表示します。
material|Motion material|运动材质|動きの材質
rigid|Rigid accent|硬质配件|硬い装飾
flower|Rosette|胸花与结饰|花飾り
fitted|Fitted cloth|贴身面料|密着した布
hair|Long hair|长发|長い髪
fringe|Fringe|短发与刘海|前髪
chain|Pendant|悬挂饰品|ペンダント
ear_wing|Ear plume|耳侧羽翼|耳の羽根
fabric|Draped cloth|垂坠织物|垂れ布
ruffle|Ruffle|荷叶边|フリル
skin|Body|身体|身体
paint|Face paint|五官与表情|表情
pixels|Source size|原图尺寸|元画像サイズ
position|Position|左上坐标|左上の位置
placement|Registration|图层定位|配置
stack|Draw order|绘制顺序|描画順
opacity|Opacity|不透明度|不透明度
plate|Download PNG|下载原图层|PNG を保存
replace|Replace PNG|替换图层|画像を差し替え
replaceHint|Choose a transparent PNG with the same pixel dimensions. A new source revision will be created.|上传相同像素尺寸的透明 PNG，将另存为新的源稿版本。|同じサイズの透過 PNG を選択します。新しい版として保存します。
save|Save revision|另存新版本|新しい版を保存
saveHint|This decision applies on the next bind.|新材质将在下一次绑定时生效。|次回のバインドに反映されます。
source|Layered source|分层源稿|分割済み原画
art|Illustration|原画|原画
ready|QA passed|自动检查通过|自動検査済み
needs_review|Needs review|待复核|要確認
working|Processing|制作中|処理中
failed|Build failed|制作失败|処理に失敗
upload|Import drawing|导入立绘|立ち絵を読み込む
draw|Generate draft|生成原画|原画を生成
layout|Import layers|导入分层|レイヤーを読み込む
restore|Branch from here|从此版本新建|この版から分岐
materialRev|Material edit|材质修订|材質の変更
build|Bind and export|绑定并导出|バインドと出力
auto|Generate full model|一键生成模型|モデルを一括生成
cut|Split layers|自动拆图|自動パーツ分け
approved|Approved|已签核|承認済み
approve|Approve version|签核此版|この版を承認
unresolved|Resolve all open notes before approving.|请先处理这版尚未解决的批注。|未解決のコメントを確認してください。
latest|Latest|最新|最新
previous|Previous|上一版|前の版
open|Open|打开|開く
reviewer|Your name|审阅人|担当者
comment|Add note|添加批注|コメントを追加
note|Revision note|版本说明|変更内容
write|Describe a change or check…|写下需要调整或核查的细节…|変更内容や確認事項を入力…
pass|Layer checked|图层已核对|確認済み
checkLayer|Check layer|确认图层|確認する
whole|Whole model|整个模型|モデル全体
resolve|Resolve|标记解决|解決
reopen|Reopen|重新打开|再開
resolved|Resolved|已解决|解決済み
notes|Notes|批注|コメント
noNotes|No notes on this version.|此版暂无批注。|この版にはコメントがありません。
openNotes|Open notes|待处理|未解決
coverage|Checked|已核对|確認済み
checks|Build checks|自动检查|自動検査
conversion|Export differences|格式转换差异|出力時の差異
match|Still foreground match|静态前景还原率|静止時の前景一致率
replay|Motion samples|动作采样点|動作のサンプル数
planNotes|Cut suggestions|拆分建议|分割の提案
close|Close|关闭|閉じる
cancel|Cancel|取消|キャンセル
create|Create model|创建模型|作成
name|Model name|模型名称|モデル名
profile|Motion profile|运动档位|動作プロファイル
half_body|Half body|半身|上半身
full_body|Full body|全身|全身
framing|Framing|画幅|構図
calm|Calm|轻柔|穏やか
lively|Lively|灵动|軽快
dancer|Dancer · full workflow|舞者 · 完整流程|ダンサー・全工程
artFile|Drawing · PNG, JPEG or WebP|立绘 · PNG、JPEG 或 WebP|立ち絵 · PNG、JPEG、WebP
prompt|Describe your character|描述角色|キャラクターの説明
consent|Send art or prompts to my image provider. Charges may apply.|允许向我配置的图像服务发送原画或描述，可能产生费用。|画像や説明を設定済みサービスに送ります。料金が発生する場合があります。
newRev|New illustration|新原画|原画を追加
branchHint|Create a new source revision from this snapshot. History and compiled files stay intact.|从此快照新建源稿版本，保留原有历史与导出文件。|このスナップショットから新しい原画版を作成します。過去の出力は保持されます。
confirmArt|Confirm this drawing for production. You can stop at the layered PSD or continue through export.|确认使用此稿制作。可先审阅分层 PSD，也可直接完成绑定和导出。|この原画を使用します。分割後に確認するか、出力まで続けられます。
confirmBuild|Create a separate revision and run the local compiler. Source layers stay intact.|新建独立版本并在本机运行编译，当前源稿保持不变。|新しい版でローカルコンパイラを実行します。元のレイヤーは保持されます。
no_portrait|Install verified weights and PyTorch, or explicitly select native resolution.|请安装已校验的权重和 PyTorch，或明确选择保留原图分辨率。|検証済みの重みと PyTorch を用意するか、原寸モードを選択してください。
no_images|Drawing and separation require Nano Banana 3 access.|生图与拆层需要 Nano Banana 3 权限。|原画生成とパーツ分けには Nano Banana 3 の利用権が必要です。
nativeHint|Native texture mode. Small facial details may look softer up close. Separation and QA are unchanged.|已选择原图分辨率。五官特写可能较柔和，拆层和验收流程保持不变。|原寸モードです。顔の細部は拡大時に甘くなる場合があります。分割と検査は通常どおり行います。
nativeUsed|This revision kept the original portrait resolution.|该版本保留了面部原图分辨率，未做局部超分。|この版は顔のテクスチャを原寸で保持しています。
detailReport|Portrait detail · JSON|面部纹理记录 · JSON|顔のテクスチャ記録 · JSON
no_compiler|Binding requires PSD2Live, Node, Cubism Web SDK and Chrome or Chromium.|绑定需要 PSD2Live、Node、Cubism Web SDK 和 Chrome 或 Chromium。|バインドには PSD2Live、Node、Cubism Web SDK と Chrome または Chromium が必要です。
images|Image provider|图像服务|画像サービス
compiler|PSD2Live|PSD2Live|PSD2Live
sdk|Cubism Web SDK|Cubism Web SDK|Cubism Web SDK
node|Node.js|Node.js|Node.js
configured|Detected|已检测到|検出済み
missing|Not configured|未配置|未設定
local|Local workspace|本地工作区|ローカル環境
setupHelp|Set environment variables on your computer, then restart Studio. Keys stay on the server. See the README for setup.|请在电脑上设置环境变量并重启工作台。密钥仅由服务端读取，详见 README。|環境変数を設定後、再起動してください。キーはサーバー側のみで使用します。手順は README にあります。
requirements|Production requirements for workflow 8.4. Missing tools stop the corresponding stage.|8.4 制作依赖。缺少必要的模型或工具会阻止相关步骤。|8.4 の必須環境です。不足がある工程は実行できません。
ffmpeg|FFmpeg · libx264|FFmpeg · libx264|FFmpeg · libx264
weights|Real-ESRGAN weights|Real-ESRGAN 权重|Real-ESRGAN の重み
torch|PyTorch + NumPy|PyTorch 与 NumPy|PyTorch と NumPy
no_encoder|Action previews require FFmpeg with libx264.|动作验收需要支持 libx264 的 FFmpeg。|動作の検証には libx264 対応の FFmpeg が必要です。
portrait|Real-ESRGAN + PyTorch|Real-ESRGAN 与 PyTorch|Real-ESRGAN と PyTorch
browser|Chrome / Chromium|Chrome / Chromium|Chrome / Chromium
unmapped|No binding data|无绑定数据|未バインド
none|No downloadable files yet.|此版暂无导出文件。|出力ファイルはまだありません。
noResults|No matching layers|没有找到图层|一致するレイヤーがありません
noSource|Split a drawing to inspect its layers.|完成拆图后可逐层检查。|分割後にレイヤーを確認できます。
noMotion|Bind the source to test its motion.|绑定后可测试实际运动。|バインド後に動きを確認できます。
noCompare|Save a second revision to compare changes.|保存第二版后可对照差异。|次の版を保存すると比較できます。
native|Live preview|实时预览|リアルタイム表示
performance|Motions and expressions|动作与表情|モーションと表情
renderMeshes|Art meshes|绘制网格|アートメッシュ
physicsGroups|Physics groups|物理组|物理演算グループ
axisHint|Preview only. The rig stays unchanged.|仅用于试动，不会改写绑定。|プレビュー専用です。リグは変更されません。
resetAxis|Reset this control|复位当前参数|このパラメータをリセット
ids|Layer and parameter IDs|图层与参数 ID|レイヤーとパラメータの ID
follow|Follow cursor|跟随鼠标|カーソル追従
play|Play|播放|再生
pause|Pause|暂停|一時停止
reset|Reset pose|复位|リセット
blink|Blink|眨眼|まばたき
mouth|Mouth|口型|口の開き
angle|Turn|转头|顔の向き
pitch|Tilt|俯仰|上下
rest|Neutral|中性姿态|基本姿勢
switch|Switch version|切换版本|版を切替
stale|The project changed. Refresh to see the latest revision.|项目已有更新，请刷新查看最新版本。|更新があります。再読み込みしてください。
busy|This model is already processing.|该模型正在制作中。|すでに処理中です。
invalid|Check the input and try again.|请检查输入内容。|入力を確認してください。
bad_image|Check the format and pixel dimensions.|请检查图片格式和像素尺寸。|画像の形式とサイズを確認してください。
error|Unable to complete the request.|操作未完成。|処理できませんでした。
wait|You can review another version while this runs.|处理期间可以切换到其他版本审阅。|処理中は別の版を確認できます。
empty|Start with a drawing|从一张立绘开始|立ち絵から始める
recovery|Check settings and use the CLI to resume a build.|请检查设置，可在命令行续跑构建。|設定を確認し、CLI からビルドを再開してください。
columns|Layer changes|图层差异|変更点
view|View|查看|表示
help|Shortcuts|快捷键|ショートカット
clear|Clear selection|取消选择|選択を解除
sourceRef|Source artwork|源稿|原画
check|Confirm|确认|確認
bad_layout|The layout or its registered images are invalid.|布局或对应的图片无效。|配置情報または画像を確認してください。
bad_spec|Check the design settings and framing.|请检查制作要求和画幅。|デザイン設定と構図を確認してください。
layer_ids|Every layer needs a unique ID.|每个图层都需要唯一编号。|レイヤーごとに固有の ID が必要です。
no_art|Choose an artwork revision first.|请先选择原画版本。|原画の版を選択してください。
no_replay|Native motion replay is missing. Inspect the build.|缺少原生回放证据，请检查构建记录。|動作の検証記録がありません。ビルドを確認してください。
no_source|Choose a revision with editable layers.|请选择含有可编辑图层的版本。|編集用のレイヤーがある版を選択してください。
no_topology|No matching compiled mesh was found.|找不到与图层匹配的已绑定网格。|対応するメッシュが見つかりません。
not_found|Model, revision or layer unavailable.|找不到模型、版本或部件。|モデル、版またはパーツが見つかりません。
unfinished|This revision has no completed result.|此版本还没有完成的结果。|この版には完了した結果がありません。
download0|Delivery · JSON|交付说明 · JSON|納品情報 · JSON
download1|Motion · PNG|动作 · PNG|動作 · PNG
download2|Parts · JSON|分层检查 · JSON|パーツ検査 · JSON
download3|Layout · JSON|布局 · JSON|配置情報 · JSON
download4|Source · ZIP|可编辑源文件 · ZIP|編集用データ · ZIP
download5|Motion QA · JSON|动作检查 · JSON|動作検査 · JSON
download6|Pose sheet · PNG|姿势一览 · PNG|ポーズ一覧 · PNG
download7|Layer QA · PNG|图层检查 · PNG|レイヤー検査 · PNG
download8|Motion surfaces · JSON|运动分件 · JSON|可動面 · JSON
download9|Preflight · JSON|拆面规划 · JSON|事前検査 · JSON
download10|Eye QA · PNG|眼部检查 · PNG|目の検査 · PNG
download11|Head QA · PNG|头部检查 · PNG|頭部検査 · PNG
download12|Pitch · PNG|俯仰 · PNG|上下 · PNG
bindingPath|Find rig parameters|查找绑定参数|リグのパラメータを確認
meshId|ArtMesh ID|网格 ID|アートメッシュ ID
directAxes|Direct parameters|自身参数|直接のパラメータ
fromParent|Inherited parameters|父级参数|親のパラメータ
fromPhysics|Physics outputs|物理输出|物理演算の出力
packedDensity|Atlas texels per drawing pixel|贴图采样密度|アトラスの画素密度
editIndex|Layer and control index · CSV|分层与参数索引 · CSV|レイヤーとパラメータの対応表 · CSV
editMap|Mesh and texture inspection · JSON|网格与贴图检查 · JSON|メッシュとテクスチャの確認 · JSON
matteProof|Silhouette cleanup · JSON|透明边清理记录 · JSON|輪郭の補正記録 · JSON
releaseStep|Quick turn · largest tip step|快转后发梢最大单帧位移|速い振り向き後の毛先の最大移動量
releaseSpan|Quick turn · swing range|快转后发梢回摆范围|速い振り向き後の毛先の振れ幅
releaseHint|Each 0.25 s turn starts at rest. The step uses the larger side. Range uses the mirrored average. Both use face width.|每侧从静止开始，0.25 秒转到目标。单帧位移取较大的一侧，回摆范围取左右镜像平均，两项都按正面脸宽计算。|左右別々に静止状態から 0.25 秒で回転。移動量は左右の最大値、振れ幅は左右を反転して平均した値です。単位は正面の顔幅です。
turnReview|Head turns|转头检查|顔の向きの確認
faceProjection|Face projection|五官透视|顔の遠近感
measuredTurn|Measured|已测量|計測済み
fittedTurn|Calibrated|已校准|補正済み
partialTurn|Partial|部分测量|一部のみ
unknownTurn|Unmeasured|未测量|未計測
partialHint|Eye measurements are available. The rig has no separate nose or mouth mesh for the missing values.|眼部数据可用。鼻或嘴缺少独立网格，对应数据留空。|目の計測値を表示できます。鼻または口の独立メッシュがない項目は空欄です。
turnRoom|Inspect turns|同步看转头|向きを合わせる
turnSheet|Turns and underpaint · PNG|转头与底画 · PNG|顔の向きと下地 · PNG
turnCheck|Turn evidence · JSON|转头实测 · JSON|向きの測定値 · JSON
strandCheck|Strand geometry · JSON|发束网格 · JSON|毛束メッシュ · JSON
rootPeak|Roots after a stop|停转后发根横移|停止後の根元の移動
tipPeak|Tips after a stop|停转后发梢横移|停止後の毛先の移動
turnUnits|Peak travel relative to face width over 75 frames per side.|左右各保持 75 帧，横移峰值按正面脸宽计算。|左右各 75 フレームの最大移動量を正面の顔幅で割った値です。
revealFrames|Gaps on reversal|换向露底次数|切り返し時の隙間
revealSize|Largest gap on reversal|换向最大露底|切り返し時の最大の隙間
turnFolds|Folds per strand × pose|翻面次数 / 发束与姿态组合|反転数 / 毛束と姿勢の組み合わせ
turnOpen|Check the silhouette. For hair without a verified continuous backing, some gaps may be intentional.|请看鬓角轮廓。未确认有连续的后发底画，部分留空可能是原画设计。|連続した後ろ髪の下地が確認できません。意図した隙間かどうか、輪郭を確認してください。
turnNote|Samples with a gap in six direction changes. Area in pixels at 768 × 660.|六次换向中出现鬓角露底的采样次数。面积按 768 × 660 取景计算。|6 回の切り返しでこめかみに隙間が出たサンプル数。面積は 768 × 660 の画像で測定します。
turnLack|No turn measurement for this rig.|当前模型没有可用的转头测量。|このモデルの向きは未計測です。
turnSolo|Current revision only|仅当前版本|現在の版のみ
turnHead|Head and shoulders|头肩|肩から上
turnFrame|Framing|取景|表示範囲
turnPair|Compare head turns|转头对照|顔の向きの比較
turnCircle|Circle|环形跟随|円を描く
turnSway|Left and right|左右跟随|左右に振る
turnLift|Up and down|上下跟随|上下に振る
turnStop|Stop and center|停止并回中|停止して中央へ
turnLoading|Loading native preview…|正在加载原生预览…|プレビューを読み込み中…
turnUnsupported|No shared head angle range.|缺少共同的头部参数范围。|共通する頭の可動範囲がありません。
turnHint|Poses use the shared angle range. Movement uses the same cursor with each rig’s own physics.|定格取双方共同角度。跟随使用同一条鼠标轨迹，各自的物理设置生效。|静止時は共通の角度を使います。追従時は同じ軌跡で各モデルの物理演算を確認できます。
turnSame|Matched poses use the same angles. Follow a path to watch the hair settle.|点九宫格切换头姿，也可以播放跟随轨迹观察头发回落。|ボタンで向きを指定するか、追従動作で髪の揺れを確認できます。
turnChoose|Pose grid|九宫格头姿|顔の向き
turnMotion|Shared motions|共同动作|共通モーション
pending|Queued|等待执行|待機中
`.trim();
export const languages = ["en", "zh", "ja"];
const entries = Object.fromEntries(
  phrases.split("\n").map((line) => {
    const [id, ...row] = line.split("|");
    return [id, row];
  }),
);
const choice =
  localStorage.getItem("kinu.language") || navigator.language.split("-")[0];
export const lang = languages.includes(choice) ? choice : "en";
document.documentElement.lang = lang === "zh" ? "zh-CN" : lang;
export function t(id) {
  return entries[id]?.[languages.indexOf(lang)] ?? id;
}
