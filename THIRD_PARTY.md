# Third-party components

KinuRig's original code is distributed under the [MIT license](LICENSE). Other components, model weights, hosted services and art have separate terms. This repository includes no customer characters, vendor SDK archive, provider credentials, model weights or PSD2Live application.

| Component | Boundary and source |
| --- | --- |
| [PSD2Live](https://github.com/tsunehimatoi/psd2live) | Install as a standalone executable. KinuRig invokes the external CLI and MCP process for binding and export. Its application source is excluded. Keep the [web runtime notice](src/kinurig/engine/resources/wallpaper_web/LICENSE-runtime.txt) with the separately produced web player. |
| [Live2D Cubism SDK for Web](https://www.live2d.com/en/sdk/download/web/) | Obtain the SDK and accept its terms separately. The local setup uses the official Core and Framework and preserves their notices outside the checkout. Check the relevant terms before distributing a player or model. |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) and [PyTorch](https://pytorch.org/) | The installer places the selected weights and inference environment outside the repository by default. Consult the upstream terms for each artifact. |
| [Gemini API](https://ai.google.dev/) | Image generation and decomposition require an account with appropriate model access. Provider usage terms and billing apply. |
| Node.js, esbuild, Chromium, Chrome and FFmpeg | Local tools. Install according to their respective terms. Use FFmpeg with libx264 for QA previews. |
| Python packages | The Python distribution lists direct requirements in `pyproject.toml`. The reproducible checkout pins transitive dependencies in `uv.lock`. Preserve upstream notices when redistributing dependencies. |

Review ownership and distribution rights for every input, generated layer and output before publishing. KinuRig's code license does not grant rights to third-party characters or logos.
