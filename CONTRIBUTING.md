# Contributing

Use a clean checkout with uv and Python 3.13. Keep all private work outside the repository. The offline checks use synthetic data and require no image account.

```bash
uv sync --frozen --extra dev --python 3.13
uv run --frozen --extra dev ruff format --check src tests
uv run --frozen --extra dev ruff check src tests
uv run --frozen --extra dev pytest -q
uv build
```

Keep general movement rules in the engine and drawing-specific decisions in private plans. Explain the failure mode, affected inputs and verification in the change description. Include the exact workflow version and compiler version for integration results. Identify skipped or unmeasured stages explicitly. For interface changes check English, Simplified Chinese and Japanese at multiple viewport sizes with an empty library and an existing revision. Keep CLI and Studio on the same production path.

Run `git diff --cached --check` and `gitleaks git . --redact` before publication. Inspect the staged files for art, local paths, service identifiers and licensed binaries. Never upload a model, API response, customer name or private screenshot with a patch. See [SECURITY.md](SECURITY.md).

## Releasing a skill update

The installed skill uses a fixed engine commit. Commit changes to `src/`, `scripts/` and the lockfile first. Set `revision` in `skills/kinurig/scripts/kinurig.sh` to that full Git SHA in the next commit. Keep the pinned commit reachable on the public remote. Verify a fresh project install and a repeat launch outside a source checkout. Never put SDK archives, credentials, private service URLs or a model inside the skill.
