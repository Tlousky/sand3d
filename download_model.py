from __future__ import annotations

import argparse
import os
from pathlib import Path
import urllib.request

DEFAULT_REPO_ID = "Sandflow/dust-research-v1-9b"
ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = ROOT_DIR / "models" / "dust-research-v1-9b"
DEFAULT_HF_CACHE = ROOT_DIR / ".hf-cache"
os.environ.setdefault("HF_HOME", str(DEFAULT_HF_CACHE))
QWEN35_KERNEL_REPOS: tuple[str, ...] = (
    "kernels-community/fla",
    "kernels-community/mamba-ssm",
    "kernels-community/activation",
    "kernels-community/einops",
)
EXAMPLE_TEAPOT_URL = (
    "https://raw.githubusercontent.com/Sandflow-ai/comfyui-dust/main/"
    "example_workflows/dust_example_teapot.png"
)


def has_complete_local_snapshot(target_dir: Path) -> bool:
    config = target_dir / "config.json"
    single = target_dir / "model.safetensors"
    sharded = target_dir / "model.safetensors.index.json"
    if not config.exists():
        return False
    if single.exists() and single.stat().st_size > 0:
        return True
    return sharded.exists() and sharded.stat().st_size > 0


def ensure_example_assets(assets_dir: Path) -> Path:
    assets_dir.mkdir(parents=True, exist_ok=True)
    teapot_path = assets_dir / "example_teapot.png"
    if not teapot_path.exists() or teapot_path.stat().st_size == 0:
        tmp_path = teapot_path.with_suffix(".png.part")
        urllib.request.urlretrieve(EXAMPLE_TEAPOT_URL, tmp_path)
        tmp_path.replace(teapot_path)
    return teapot_path


def download_dust_model(
    repo_id: str = DEFAULT_REPO_ID,
    target_dir: Path = DEFAULT_MODEL_DIR,
    *,
    force: bool = False,
) -> Path:
    os.environ.setdefault("HF_HOME", str(DEFAULT_HF_CACHE))
    from huggingface_hub import snapshot_download

    target_dir.mkdir(parents=True, exist_ok=True)
    if force or not has_complete_local_snapshot(target_dir):
        snapshot_path = snapshot_download(
            repo_id=repo_id,
            local_dir=str(target_dir),
        )
        resolved = Path(snapshot_path)
    else:
        resolved = target_dir
    if not has_complete_local_snapshot(resolved):
        raise RuntimeError(f"Incomplete model snapshot in {resolved}")
    for kernel_repo in QWEN35_KERNEL_REPOS:
        cache_slug = "kernels--" + kernel_repo.replace("/", "--")
        if force or not (DEFAULT_HF_CACHE / "hub" / cache_slug).exists():
            try:
                snapshot_download(repo_id=kernel_repo, repo_type="kernel")
            except Exception:
                pass
    ensure_example_assets(ROOT_DIR / "examples")
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Sandflow Dust 9B weights locally.")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--force", action="store_true", help="Re-verify snapshot against Hugging Face Hub.")
    args = parser.parse_args()
    path = download_dust_model(repo_id=args.repo_id, target_dir=args.target_dir, force=args.force)
    weights = path / "model.safetensors"
    if weights.exists():
        size_gb = weights.stat().st_size / (1024**3)
        print(f"Ready: {path} (model.safetensors = {size_gb:.2f} GiB)")
    else:
        print(f"Ready: {path}")


if __name__ == "__main__":
    main()
