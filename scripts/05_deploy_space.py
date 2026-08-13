"""Stage 5: create/update the Hugging Face Space and upload the built application.

    python scripts/05_deploy_space.py [--space NAME] [--private] [--no-secret]

Uses the Hub API rather than a git remote, so the write token is never persisted
into `.git/config`. The runtime LLM key is set as a **Space secret**, never
committed -- `.env` is git-ignored and excluded from the upload.

Requires HF_TOKEN. Sets GOOGLE_API_KEY and LLM_PROVIDER as Space secrets if present.
All output is redacted so no credential can reach a log.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402  (loads .env)

SECRET_ENVS = ("HF_TOKEN", "GOOGLE_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY",
               "OPENAI_API_KEY")


def say(*parts: object) -> None:
    text = " ".join(str(p) for p in parts)
    for name in SECRET_ENVS:
        value = os.getenv(name, "")
        if len(value) > 8:
            text = text.replace(value, "***REDACTED***")
    print(text, flush=True)


# Everything the deployed app does not need. data/raw_images is 130 MB of
# regenerable source imagery; .env holds secrets; caches are noise.
IGNORE = [
    ".env",
    ".git/*",
    ".git/**",
    "data/raw_images/*",
    "data/raw_images/**",
    "**/__pycache__/**",
    "**/*.pyc",
    ".pytest_cache/**",
    ".claude/**",
    "PLAN.md",
    "*.log",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--space", default="saree-visual-search")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--no-secret", action="store_true",
                        help="skip setting the LLM key as a Space secret")
    args = parser.parse_args()

    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        say("FAILED: HF_TOKEN is not set. Cannot deploy.")
        return 2

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.space}"
    say(f"target Space: {repo_id}  (private={args.private})")

    # 1. Create (idempotent).
    # SDK is "docker", not "streamlit": Spaces has retired the streamlit SDK and
    # create_repo now rejects it with
    #   Invalid option: expected one of "gradio"|"docker"|"static"
    # The Dockerfile runs Streamlit on the port declared as app_port in README.md.
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        private=args.private,
        exist_ok=True,
    )
    say("Space exists or was created (SDK: docker).")

    # 2. Secrets BEFORE upload, so the first build already has them.
    if not args.no_secret:
        provider = os.getenv("LLM_PROVIDER", "gemini").strip() or "gemini"
        api.add_space_variable(repo_id=repo_id, key="LLM_PROVIDER", value=provider)
        say(f"set Space variable LLM_PROVIDER={provider}")

        model = os.getenv("LLM_MODEL", "").strip()
        if model:
            api.add_space_variable(repo_id=repo_id, key="LLM_MODEL", value=model)
            say(f"set Space variable LLM_MODEL={model}")

        key_env = {"gemini": "GOOGLE_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
                   "openai": "OPENAI_API_KEY"}.get(provider, "GOOGLE_API_KEY")
        key = os.getenv(key_env, "").strip()
        if key:
            api.add_space_secret(repo_id=repo_id, key=key_env, value=key)
            say(f"set Space SECRET {key_env} (value not shown)")
        else:
            say(f"WARNING: {key_env} not set locally; the Space will use the "
                "deterministic fallback until the secret is added.")

        # Raises the Hub download rate limit while the model checkpoint is fetched
        # on first boot, which makes the initial cold start more reliable.
        api.add_space_secret(repo_id=repo_id, key="HF_TOKEN", value=token)
        say("set Space SECRET HF_TOKEN (value not shown)")

    # 3. Upload the application.
    say("uploading… (1,059 thumbnails plus index artifacts, this takes a few minutes)")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="space",
        folder_path=str(config.ROOT),
        ignore_patterns=IGNORE,
        commit_message="Deploy saree visual similarity search",
    )

    url = f"https://huggingface.co/spaces/{repo_id}"
    say(f"\nDONE. Space URL: {url}")
    say("The first build takes ~5-10 minutes, most of it installing torch.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
