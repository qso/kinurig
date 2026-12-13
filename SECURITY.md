# Local security and image costs

Run KinuRig on a trusted workstation. Studio binds to loopback and checks Host and Origin. Anyone with access to the local account can use the library. Review names identify decisions and do not authenticate users. Keep the server off shared networks, reverse proxies and public tunnels.

## Credentials

- Inject `GEMINI_API_KEY` through the server environment. Avoid shell history, command arguments, `.env` files, screenshots and repository secrets. Only presence is shown in Studio. Start a new server process after changing it.
- KinuRig removes that variable from the environment inherited by ordinary subprocesses. A background job authorized for image requests receives it via its environment and moves it into process memory on start. Do not run untrusted plugins, compilers, Python environments or browser extensions alongside credentials.
- Install the SDK from the original verified archive. The SR worker accepts only the pinned weights. Keep dependency caches private. For an incident revoke the key with the provider, replace it locally, check usage and review repository history before sharing any material.

## Data and billing

Local import, revision comparison, inspection and binding from finished layers use local data. Drawing from a prompt, separation, automatic building from art and resuming image operations can transmit prompts, images, crops and variants to Google's image service. One operation can perform multiple paid requests. Confirm rights, quota and data handling with the provider first. The explicit image permission applies to the requested operation. An interrupted request can still cost money. Inspect provider history and job usage before reissuing it.

`KINURIG_HOME`, job folders, temporary files, QA caches and archives may contain artwork, design prompts, comments, responses, identifiers and local paths. Keep them outside version control. Review export contents before delivery. Use an encrypted local disk and restrict backups. Import only trusted artwork and layout packages.

Report suspected issues privately to the project's maintainers with redacted reproduction steps and version information. Never attach a credential, a full user library, licensed reference art or a customer model to a public issue.
