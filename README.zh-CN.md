# KinuRig · 从立绘到可编辑的 Live2D

[English](README.md) · 简体中文 · [日本語](README.ja.md)

[![从原画拆图到鼠标跟随，点击播放 KinuRig 完整演示](docs/workflow-preview.gif)](https://d1.music.126.net/dmusic/kinurig/kinurig-v8-halo-3842c26c3913.mp4)

**[▶ 播放完整演示 · 33 秒](https://d1.music.126.net/dmusic/kinurig/kinurig-v8-halo-3842c26c3913.mp4)** · 1080p60 · Halo

这段演示录自 V8，部分制作过程经过剪辑和加速。当前工作台使用 8.4 流程。演示角色的模型文件和配乐不随源码分发。

KinuRig 把 **8.4 泛用制作流程**放进本地工作台、JSON 命令行和 [Agent 技能](skills/kinurig/SKILL.md)。可以从一张立绘、一句话或已经配准的分层开始。确认原画后，可以一键拆图、绑定、导出和检查，也可以停在分层阶段，交给画师修正，再由绑定师和审阅人继续。

[8.4 更新说明](docs/workflow-8.4.md#changes-in-84) · 可对比快慢转头后的发梢回摆，核对透明边清理记录，并用导出的 CSV 从图层查到网格和控制参数。

```text
原画确认 → 分层与遮挡补全 → 按运动规划拆面 → 网格与材质绑定 → 原生动作回放
              ↓                  ↓                  ↓               ↓
           分层 PSD          配准 PNG 与清单     Cubism 工程     VTube / Web
```

**先看转头，再决定是否交付。** 打开「审阅 → 同步看转头」，左边选旧版，右边保留新版。用同一条鼠标轨迹，看远侧眼睛怎么收、鬓角有没有露底、停下时发根和发梢怎么回落。也可以[导出同机位对照图和测量结果](docs/turn-review.md)。

## 用 Agent 开始

把这一句话发给能操作终端的 Agent。

> 请运行 `npx skills add qso/kinurig` 安装 kinurig 技能，再用它安装并打开 KinuRig 工作台。使用默认高画质，检查依赖，给我本地地址。先不要生成角色或调用付费接口。

自己装技能也可以。在你的项目目录执行下面这条命令，选好 Agent，再对它说「用 kinurig 安装并打开工作台」。

```bash
npx skills add qso/kinurig
```

**命令安装技能，首次调用技能才会安装制作工具。** 如果当前会话没有发现技能，请重新打开 Agent。安装需要 Node.js（含 npx）、Git、Bash、curl 和 tar。技能会在用户目录准备固定版本的引擎、uv、Python、PSD2Live、FFmpeg、浏览器和默认的局部超分环境。不需要手动克隆仓库。

完整制作还需要你本人完成两步。

1. 在 [Live2D 官网](https://www.live2d.com/en/sdk/download/web/) 获取 `CubismSdkForWeb-5-r.4.zip`。若最新版不匹配，在「Download Older Versions」中选择 5-r.4。把原始 ZIP 放进「下载」目录。告诉 Agent「继续安装」即可。已有可用运行环境会复用。
2. 通过本机环境设置 `GEMINI_API_KEY`，或请 Agent 给出 `studio --ask-key` 启动命令，在自己的终端隐藏输入。后者只对这次工作台会话有效。不要把密钥发到聊天里。

**接着做模型**，例如「用 kinurig 把这张全身立绘先拆成分层，停下来让我检查发梢和衣摆」。也可以说「继续上次的模型，对比最近两个版本」。[安装与排障](docs/agent-install.md)

**可选的原图分辨率模式**。默认会给低分辨率的五官、前发等小图层做 Real-ESRGAN 局部超分。如果不想安装权重和 PyTorch，在运行安装脚本前执行 `export KINURIG_PORTRAIT=native`，每次启动工作台或运行 CLI 也使用该设置。也可以直接在上面的提示词中指定这个模式。它保留原始像素，特写可能不够锐利。抠图、自动分层、表情和绑定验收照常运行，图片 API 仍然必需。要恢复默认模式，执行 `unset KINURIG_PORTRAIT`，重新运行安装脚本并重启工作台。已有版本不会被改写。

## 手动安装与依赖说明

已在 macOS Apple Silicon 验证。手动安装需准备 Bash、[uv](https://docs.astral.sh/uv/)、含 `npx` 的 Node.js 和 `curl`。缺少带 `libx264` 的 FFmpeg 时，安装脚本会在项目虚拟环境中补齐。Linux 尚未完整实测。请将原画、SDK 和模型数据保存在源码目录外。

| 必需能力 | 配置方式 |
| --- | --- |
| 原画、分层、表情差分 | 准备一个能访问 `gemini-nano-banana-3`、Interactions API 和 `layer_decomposition` 的 `GEMINI_API_KEY`。账号还需要相应权限和额度。 |
| 面部细节（默认） | 安装脚本在隔离环境安装 PyTorch，下载并校验 [Real-ESRGAN animevideov3](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) 权重。 |
| 绑定与导出 | 安装脚本会复用已有的 PSD2Live。找不到时，自动下载官方 [PSD2Live 3.9.1](https://github.com/tsunehimatoi/psd2live/releases/tag/v3.9.1)（约 200 MB），校验 SHA-256 后装到 `KINURIG_HOME/tools`。支持 macOS 和 Linux 的 arm64、x86_64 架构。 |
| 原生预览与验收 | 在 [Live2D 官网](https://www.live2d.com/en/sdk/download/web/) 获取原版 `CubismSdkForWeb-5-r.4.zip`，保持压缩包原样。脚本校验后在本机构建运行环境。浏览器用 Chrome 或 Playwright Chromium。 |

进入本目录，替换第一行的 SDK 路径。第二行会隐藏密钥输入。新终端需要重新导出环境变量，也可以用自己的密钥管理器注入。程序不会读取 `.env.example` 或相邻工程的配置。

```bash
bash scripts/bootstrap.sh "/绝对路径/CubismSdkForWeb-5-r.4.zip"
export GEMINI_API_KEY="$(.venv/bin/python -c 'import getpass; print(getpass.getpass("Gemini API key: "))')"
uv run --frozen kinurig doctor --strict
uv run --frozen kinurig studio
```

打开 **http://127.0.0.1:8741**，切到简体中文。`doctor --strict` 缺项时退出码为 **2**。它只检查本机工具、权重校验和凭据是否存在，不发送图片，也无法确认在线额度。自动生产会在所需依赖缺失时停止。已经完成的分层可直接进入绑定。每次需要付费图片服务的操作都要明确授权，原画、局部图和提示词可能发往服务商。使用客户素材前请先了解[数据和费用](SECURITY.md)。

## 第一次做模型

1. **选择输入。** 新建模型，选半身或全身和运动档位。建议用 `dancer` 走完整的运动拆面流程，另有 `lively`、`calm`。使用有权处理的原图，尽量让手指、发梢和腰线清晰，场景单独放置。用提示词起稿会先生成原画，等待你确认。
2. **确认原画。** 直接开始完整构建，或先拆图。先拆图时，在部件树里搜索、隐藏、单独显示部件，观察头发移开后露出的脖子、肩部和衣领。可以替换同尺寸、同配准的 PNG，或修改材质，每次都会产生新版本。
3. **绑定与试动。** 选中分层版本做绑定，在网格页看编译后的边界点、内点和三角面。在动态页用鼠标慢慢绕圈，左右急停、上下反转，重点检查发根是否漂移、衣料是否穿帮、肘关节和闭眼是否连贯。 可按部件名或参数 ID 搜索。试动滑杆只改变当前预览，展开「图层与参数 ID」可查看原名。
4. **协作审阅。** 用对比滑杆查看两版原始分层的差别。按部件署名批注，解决后再签核。重新打开问题会撤销该版签核。从旧版恢复会产生新版本，保留现有记录。改过源图或材质后要重新绑定。
5. **确认交付。** 查看动作检查和格式转换报告。`ready` 表示自动检查通过，实际交付还要由人判断。尤其要在目标软件里检查 `.cmo3` 和 `.moc3` 的近似或丢失项。

## 命令行与 Agent

以下命令在仓库目录运行，`MODEL_ID`、`REVISION_ID`、`LAYER_ID` 用上一步 JSON 返回的实际值替换。两种路线按需选一个。

### 已经确认立绘，直接构建

```bash
uv run --frozen kinurig new Portfolio --image "$HOME/art/portrait.png" --mode full_body --profile dancer
uv run --frozen kinurig list
uv run --frozen kinurig build MODEL_ID --allow-images
uv run --frozen kinurig inspect MODEL_ID
```

### 先审分层，修改后再绑定

```bash
uv run --frozen kinurig cut MODEL_ID --base REVISION_ID --allow-images
uv run --frozen kinurig inspect MODEL_ID
uv run --frozen kinurig revise MODEL_ID --layer LAYER_ID --replace "$HOME/art/fix.png" --author Artist
uv run --frozen kinurig build MODEL_ID
uv run --frozen kinurig history MODEL_ID
```

用 `new 名称 --prompt "形象描述" --allow-images` 起稿，用 `new 名称 --layout /路径/layout_manifest.json` 导入已有分层。全身图加 `--mode full_body`。提示词和原画可通过 `--spec` 指定[结构化制作要求](docs/character-spec.schema.json)。[8.4 流程手册](docs/workflow-8.4.md)列出拆面规划、局部返修、版本冲突与恢复命令。

## 文件和排障

工作目录默认为 `~/.local/share/kinurig`。需要更换位置时，在安装前设置 `KINURIG_HOME`。停服后备份整个目录。各版本存放于 `jobs/<版本 ID>/`。

| 交付物 | 内容 |
| --- | --- |
| `layers.zip` | 单独拆图后的可审阅图层 |
| `sources.zip` | 分层 PSD、PNG、布局清单和 `.psd2live` |
| `cubism.zip` | `.cmo3`、`.can3` 和转换报告 |
| `vtube.zip`、`web.zip` | 直播追踪包、网页播放包 |
| `manifest.json`、`qa/acting-review.json` | 导出说明、原生回放结果 |

- 缺 `images` 时，在启动服务的终端配置密钥并重启。服务拒绝请求时，另查模型权限、额度和请求状态。
- 缺 `torch` 或 `weights` 时，重跑安装脚本。已有环境可用 `KINURIG_SR_PYTHON` 和 `KINURIG_SR_WEIGHTS` 指向独立解释器和指定权重。
- 已有程序可用 `KINURIG_PSD2LIVE` 指定可执行文件。无法直接下载时，在安装前用 `KINURIG_PSD2LIVE_ARCHIVE` 指定与平台匹配的官方 [PSD2Live 3.9.1](https://github.com/tsunehimatoi/psd2live/releases/tag/v3.9.1) 原始 DMG 或 tar.gz。两种方式都通过独立进程运行。
- 缺 `sdk`、`compiler` 或 `browser` 时，检查压缩包版本、可执行权限，必要时执行 `uv run --frozen playwright install chromium`。
- 工作中断时，先查 `history` 和服务方账单，再用 `resume MODEL_ID`。要继续付费操作需重新授权，避免请求未确认时重复扣费。
- `needs_review` 代表有待检查项。定位对应动作或图层，返修并重建。自动分析无法保证每幅画都达到同样的商业制作质量。

## 致谢

特别感谢 [PSD2Live](https://github.com/tsunehimatoi/psd2live) 提供绑定、导出和网页播放能力。[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) 和 [PyTorch](https://pytorch.org/) 用于增强局部细节。

感谢 [Al2d](https://github.com/handsomepwy/Al2d)、[Mesh Avatar Studio](https://github.com/shinshin86/mesh-avatar-studio) 和 [See-through](https://github.com/shitagaki-lab/see-through) 公开拆图与图像处理的探索，帮助我们设计了边缘清理、图层配准和分层检查流程。详见[第三方说明](THIRD_PARTY.md)。

[架构](docs/architecture.md) · [参与贡献](CONTRIBUTING.md) · [第三方许可](THIRD_PARTY.md) · [MIT](LICENSE)
