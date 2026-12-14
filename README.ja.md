# KinuRig · 立ち絵から編集可能な Live2D へ

[English](README.md) · [简体中文](README.zh-CN.md) · 日本語

[![パーツ分けとカーソル追従のプレビュー。クリックでデモを再生](docs/workflow-preview.gif)](https://d1.music.126.net/dmusic/kinurig/kinurig-v8-halo-3842c26c3913.mp4)

**[▶ デモを再生 · 33 秒](https://d1.music.126.net/dmusic/kinurig/kinurig-v8-halo-3842c26c3913.mp4)** · 1080p60 · Halo

映像は V8 で収録し、制作工程の一部を編集・早送りしています。現在の Studio は 8.4 の工程を使用します。デモのキャラクターモデルのファイルと音楽はソースに同梱しません。

KinuRig は **ワークフロー 8.4** をローカルの制作画面、JSON を返す CLI、[エージェント用の手順書](skills/kinurig/SKILL.md)から利用できます。立ち絵、テキスト、位置合わせ済みレイヤーのいずれかを用意します。原画を確認した後で一括ビルドを実行するか、パーツ分けの段階で止めて絵師とモデラーが調整できます。

[8.4 の変更点](docs/workflow-8.4.md#changes-in-84) · 速い動きとゆっくりした動きの後の毛先の揺れを比較できます。輪郭補正の記録と、レイヤーからメッシュやパラメータを引ける CSV も追加しました。

```text
原画の確認 → パーツ分けと隠れた部分の補完 → 可動面の設計 → メッシュと物理設定 → 動作確認
                  ↓                         ↓               ↓              ↓
                分割 PSD                 配置済み PNG      Cubism 編集用   VTube / Web
```

**納品前に、顔を振ったときの動きを確認できます。** 「レビュー → 向きを合わせる」で左に前の版、右に現在の版を表示します。同じ軌跡で動かして、奥の目の幅、こめかみの隙間、頭を止めた後の毛先の揺れを見比べます。[同じ画角で比較画像と計測結果を書き出す](docs/turn-review.md)こともできます。

## エージェントで始める

ターミナルを操作できるエージェントに次の文を渡します。

> `npx skills add qso/kinurig` で kinurig スキルを追加し、そのスキルで KinuRig Studio をインストールして開いてください。標準画質で環境を確認し、ローカル URL を教えてください。セットアップ中はキャラクター作成や有料 API の呼び出しをしないでください。

自分で追加する場合はプロジェクト内で次のコマンドを実行し、利用するエージェントを選びます。続いて「kinurig で Studio をインストールして開いて」と依頼してください。

```bash
npx skills add qso/kinurig
```

このコマンドでスキルを追加し、初回利用時に制作ツールを導入します。スキルが認識されない場合はエージェントを再起動してください。Node.js（npx を含む）、Git、Bash、curl、tar が必要です。指定バージョンのエンジン、uv、Python、PSD2Live、FFmpeg、ブラウザー、細部の高解像度化環境はユーザー領域に自動で用意します。手動でのクローンは不要です。

制作には次の二つをご用意ください。

1. [Live2D 公式サイト](https://www.live2d.com/en/sdk/download/web/) から `CubismSdkForWeb-5-r.4.zip` を取得します。必要に応じて「Download Older Versions」で 5-r.4 を選択してください。ダウンロードフォルダに置いたままセットアップの再開を依頼します。利用可能なランタイムがあれば再利用します。
2. `GEMINI_API_KEY` を環境変数で設定するか、`studio --ask-key` の起動コマンドをエージェントに確認してください。自分の端末で非表示入力したキーは現在の Studio だけで有効です。チャットにキーを貼らないでください。

次は「kinurig でこの全身立ち絵をパーツ分けし、髪と衣装の確認で止めて」「直近の二つの版を比較して」と依頼できます。[導入とトラブル対処](docs/agent-install.md)

**原寸モードを選ぶ場合**、インストール前と起動時の各シェルで `export KINURIG_PORTRAIT=native` を実行します。上記の依頼文でも指定できます。標準で小さな顔パーツや前髪に使う Real-ESRGAN と PyTorch を省き、元の画素を保持します。拡大時の精細さが下がる場合があります。切り抜き、分割、表情、バインド、検査と画像 API の要件は変わりません。標準に戻すには `unset KINURIG_PORTRAIT` の後に再セットアップして Studio を再起動します。既存の版は変更されません。

## 手動での導入と必要な環境

Apple Silicon 搭載の macOS で確認済みです。手動の場合は Bash、[uv](https://docs.astral.sh/uv/)、`npx` を含む Node.js、`curl` を用意してください。libx264 が使えない場合はローカル環境に FFmpeg を導入します。Linux は全工程を検証していません。素材や SDK はソースの外に保管してください。

| 必須の機能 | 準備するもの |
| --- | --- |
| 原画、レイヤー分解、表情差分 | `gemini-nano-banana-3`、Interactions API と `layer_decomposition` を使える `GEMINI_API_KEY`。利用権と残りの利用枠も確認してください。 |
| 顔の細部（標準） | インストーラが専用環境に PyTorch を入れ、[Real-ESRGAN animevideov3](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) の重みを SHA-256 で検証します。 |
| リギングと書き出し | 既存の PSD2Live を再利用します。見つからない場合は公式の [PSD2Live 3.9.1](https://github.com/tsunehimatoi/psd2live/releases/tag/v3.9.1)（約 200 MB）を自動で取得し、SHA-256 を検証して `KINURIG_HOME/tools` にインストールします。macOS と Linux の arm64・x86_64 に対応しています。 |
| プレビューと検査 | [Live2D 公式サイト](https://www.live2d.com/en/sdk/download/web/)から `CubismSdkForWeb-5-r.4.zip` を入手し、そのまま指定してください。セットアップ時に検証し、ローカルでビューアを組み立てます。Chrome または Playwright の Chromium を使います。 |

このディレクトリで、SDK のパスを置き換えて実行します。キーの入力は画面に表示されません。新しいシェルでは環境変数を再設定するか、シークレット管理ツールを使ってください。`.env.example` は変数名の一覧です。

```bash
bash scripts/bootstrap.sh "/absolute/path/to/CubismSdkForWeb-5-r.4.zip"
export GEMINI_API_KEY="$(.venv/bin/python -c 'import getpass; print(getpass.getpass("Gemini API key: "))')"
uv run --frozen kinurig doctor --strict
uv run --frozen kinurig studio
```

**http://127.0.0.1:8741** を開き、日本語を選びます。`doctor --strict` は不足があれば終了コード **2** を返します。ローカルの環境とキーの有無を検査します。外部 API の利用権や残高の照会は行いません。必須の機能が欠けている工程は停止します。完成済みのレイヤーはリギング工程に直接渡せます。課金対象の操作には毎回明示的な許可が必要です。画像、切り抜き、プロンプトが外部に送られるため、[データと費用](SECURITY.md)を先に確認してください。

## 最初の制作

1. **原画を確認する。** 使用許可のある立ち絵を選び、上半身または全身を指定します。動きに沿った分割には `dancer` を選びます。ほかに `calm` と `lively` があります。指、髪先、ウエストの輪郭を明確にし、背景は別にします。テキスト入力の場合は有料で原画を生成し、確認を待ちます。
2. **レイヤーを確認する。** 一括ビルドかパーツ分けを選びます。階層ツリーで検索、非表示、単独表示を使い、髪の下の首や襟を調べます。位置とサイズが一致する PNG への差し替え、材質の変更は新しい版として残ります。
3. **バインドして動かす。** メッシュ画面で実際に出力された頂点と三角形を確認します。動作画面でポインターを円状に動かし、端で切り返します。髪の根元、衣装の重なり、肘、まばたきを確認します。 パーツ名やパラメータ ID で検索できます。スライダーはプレビュー専用です。「レイヤーとパラメータの ID」を開くと元の ID が表示されます。
4. **レビューして納品する。** スライダーで二つの版を比較し、各パーツに署名付きコメントを残せます。未解決の指摘がある版は承認できません。過去の版を復元すると履歴を保ったまま新しい版になります。変更後は再ビルドし、QA と変換レポートを確認してください。

## CLI とエージェント

`MODEL_ID`、`REVISION_ID`、`LAYER_ID` は JSON の値に置き換えます。確認済みの立ち絵から一括で進める場合は次を実行します。

```bash
uv run --frozen kinurig new Portfolio --image "$HOME/art/portrait.png" --mode full_body --profile dancer
uv run --frozen kinurig list
uv run --frozen kinurig build MODEL_ID --allow-images
uv run --frozen kinurig inspect MODEL_ID
```

レイヤーを確認してから進める場合は、原画の版を指定して次を実行します。

```bash
uv run --frozen kinurig cut MODEL_ID --base REVISION_ID --allow-images
uv run --frozen kinurig inspect MODEL_ID
uv run --frozen kinurig revise MODEL_ID --layer LAYER_ID --replace "$HOME/art/fix.png" --author Artist
uv run --frozen kinurig build MODEL_ID
uv run --frozen kinurig history MODEL_ID
```

テキスト入力には `new 名前 --prompt "説明" --allow-images`、分割済みの入力には `new 名前 --layout /path/to/layout_manifest.json` を使います。全身は `--mode full_body` を追加します。原画とテキストには `--spec` で[詳細設定](docs/character-spec.schema.json)を渡せます。[工程の詳細](docs/workflow-8.4.md)に再分割と復旧の手順があります。

## 保存場所とトラブル対応

標準の保存先は `~/.local/share/kinurig` です。変更する場合はセットアップの前に `KINURIG_HOME` を指定します。Studio を停止し、ディレクトリ全体をバックアップしてください。各版は `jobs/<版 ID>/` に保存されます。

- `layers.zip` は分解したレイヤー、`sources.zip` は PSD、PNG、配置情報と `.psd2live`、`cubism.zip` は `.cmo3`、`.can3` と変換レポートを含みます。`vtube.zip` と `web.zip` は配信・再生用です。`manifest.json` と `qa/acting-review.json` で変換と再生の検査結果を確認できます。
- `images` が不足する場合はサーバーを起動したシェルにキーを設定して再起動します。API が拒否した場合は利用権と残高も確認します。
- `torch` や `weights` が不足する場合は再セットアップします。既存環境には `KINURIG_SR_PYTHON` と `KINURIG_SR_WEIGHTS` を指定できます。
- 既存の実行ファイルは `KINURIG_PSD2LIVE` で指定できます。ダウンロードできない場合は、公式の [PSD2Live 3.9.1](https://github.com/tsunehimatoi/psd2live/releases/tag/v3.9.1) から環境に合う DMG または tar.gz を取得し、実行前に `KINURIG_PSD2LIVE_ARCHIVE` に指定します。いずれも別プロセスで実行します。
- `sdk`、`compiler`、`browser` が不足する場合は ZIP の版、実行権限、ブラウザを確認します。必要なら `uv run --frozen playwright install chromium` を実行します。
- 処理が中断したら利用明細と履歴を確認してから `resume MODEL_ID` を使います。課金を伴う再開には再承認が必要です。`needs_review` の場合は該当箇所を確認して修正します。自動検査だけで作品の品質は保証できません。

## 謝辞

リギング、書き出し、Web 再生を支える [PSD2Live](https://github.com/tsunehimatoi/psd2live) に感謝します。細部の高解像度化には [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) と [PyTorch](https://pytorch.org/) を使用しています。

輪郭処理、画像の位置合わせ、パーツ分けの設計にあたり、[Al2d](https://github.com/handsomepwy/Al2d)、[Mesh Avatar Studio](https://github.com/shinshin86/mesh-avatar-studio)、[See-through](https://github.com/shitagaki-lab/see-through) の公開成果を参考にしました。[サードパーティの詳細](THIRD_PARTY.md)もご覧ください。

[設計](docs/architecture.md) · [貢献方法](CONTRIBUTING.md) · [サードパーティ](THIRD_PARTY.md) · [MIT](LICENSE)
