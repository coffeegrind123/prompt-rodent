"""Assemble the Hugging Face Space from this repository and upload it.

    HF_TOKEN=hf_... python space/publish.py [--repo ubi39lo/prompt-rodent] [--dry-run DIR]

The Space repository holds only what the image needs: rodent/, psq_rag/,
fetch_assets.py, requirements.txt, LICENSE and NOTICE from the repository
root, and from space/ the app, the Dockerfile, the extra requirements (as
space-requirements.txt) and the README with the Space's settings. Files the
Space has that are not in that set are deleted, so it always matches one
commit here. Needs huggingface_hub; the token needs write access.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPACE = ROOT / "space"
DEFAULT_REPO = "ubi39lo/prompt-rodent"

FROM_ROOT = ["fetch_assets.py", "requirements.txt", "LICENSE", "NOTICE"]
TREES = ["rodent", "psq_rag"]
FROM_SPACE = {"app.py": "app.py", "Dockerfile": "Dockerfile", "README.md": "README.md",
              "requirements.txt": "space-requirements.txt"}


def stage(dest: Path) -> None:
    for name in FROM_ROOT:
        shutil.copy2(ROOT / name, dest / name)
    for tree in TREES:
        shutil.copytree(ROOT / tree, dest / tree, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for src, name in FROM_SPACE.items():
        shutil.copy2(SPACE / src, dest / name)


def commit_id() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=DEFAULT_REPO, help="the Space's id, owner/name")
    ap.add_argument("--dry-run", metavar="DIR", help="only assemble the Space into DIR")
    args = ap.parse_args(argv)

    if args.dry_run:
        dest = Path(args.dry_run)
        dest.mkdir(parents=True, exist_ok=True)
        stage(dest)
        print(f"assembled into {dest}")
        return 0

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print("Set HF_TOKEN to a token with write access.", file=sys.stderr)
        return 2

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(args.repo, repo_type="space", space_sdk="docker", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp))
        info = api.upload_folder(repo_id=args.repo, repo_type="space", folder_path=tmp,
                                 commit_message=f"Deploy prompt-rodent {commit_id()}", delete_patterns="*")
    print(f"uploaded: {info}")
    print(f"https://huggingface.co/spaces/{args.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
