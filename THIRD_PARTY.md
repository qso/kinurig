# Third-party components

KinuRig's original code is distributed under the [MIT license](LICENSE). Other components, model weights, hosted services and art have separate terms. This repository includes no customer characters, vendor SDK archive, provider credentials, model weights or PSD2Live application.

| Component | Boundary and source |
| --- | --- |
| [PSD2Live](https://github.com/tsunehimatoi/psd2live) | Thanks to the PSD2Live team for the rigging engine and playback runtime. Bootstrap downloads the official [PSD2Live 3.9.1](https://github.com/tsunehimatoi/psd2live/releases/tag/v3.9.1) standalone application (GPL-3.0) when needed and checks the release digest. KinuRig invokes the external CLI and MCP process for binding and export. Its application source is excluded. Keep the [web runtime notice](src/kinurig/engine/resources/wallpaper_web/LICENSE-runtime.txt) with the separately produced web player. |
| [Live2D Cubism SDK for Web](https://www.live2d.com/en/sdk/download/web/) | Obtain the SDK and accept its terms separately. The local setup uses the official Core and Framework and preserves their notices outside the checkout. Check the relevant terms before distributing a player or model. |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) and [PyTorch](https://pytorch.org/) | The installer places the selected weights and inference environment outside the repository by default. Consult the upstream terms for each artifact. |
| [Gemini API](https://ai.google.dev/) | Image generation and decomposition require an account with appropriate model access. Provider usage terms and billing apply. |
| Node.js, esbuild, Chromium, Chrome and FFmpeg | Local tools. Install according to their respective terms. QA previews require libx264. If missing, bootstrap installs a hash-checked [imageio-ffmpeg](https://pypi.org/project/imageio-ffmpeg/0.6.0/) wheel locally. FFmpeg binaries are subject to their own terms. |
| [uv](https://github.com/astral-sh/uv) | The skill can install a SHA-256 verified uv binary from the official release into the local library. |
| Python packages | The Python distribution lists direct requirements in `pyproject.toml`. The reproducible checkout pins transitive dependencies in `uv.lock`. Preserve upstream notices when redistributing dependencies. |

Review ownership and distribution rights for every input, generated layer and output before publishing. KinuRig's code license does not grant rights to third-party characters or logos.

## Research acknowledgments

- [Al2d](https://github.com/handsomepwy/Al2d) informed the edge-cleanup and visual inspection workflow.
- [Mesh Avatar Studio](https://github.com/shinshin86/mesh-avatar-studio) informed image alignment and seam treatment.
- [See-through](https://github.com/shitagaki-lab/see-through) was studied as a reference for layer decomposition.
- [LangCore Live2D Studio](https://github.com/Misakago/langcore-live2d-studio/tree/7aeeec7eb5b1446a97168d82f835a2c2ffefe53a) informed our study of face projection, hair attachment and hidden paint. KinuRig implements its own measurements and editable rig corrections. No LangCore code, artwork or rig data is included.

These projects are research references. Bootstrap does not install them. The linked demo video, preview, music and characters are excluded from the MIT grant.
