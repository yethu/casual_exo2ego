"""Download the project's Hugging Face weights and verify them against assets.json."""

import json
import shutil
import sys
from pathlib import Path

from filelock import FileLock
from huggingface_hub import auth_check, get_token, hf_hub_download, login, whoami
from huggingface_hub.errors import HfHubHTTPError

from asset_inventory import sha


ROOT = Path(__file__).resolve().parents[1]

# Each entry lists the pinned revision and pairs of (Hub filename, local folder under weights/).
SOURCES = {
    "facebook/sam3": ("3c879f39826c281e95690f02c7821c4de09afae7", [
        ("sam3.pt", "body/sam3"),
    ]),
    "Ruicheng/moge-2-vitl-normal": ("cb0e8bbd6b1e243589717c78e750b1ba4c093acf", [
        ("model.pt", "body/moge-2-vitl-normal"),
    ]),
    "facebook/sam-3d-body-dinov3": ("11aaa346c7204874a1cbafe3d39a979080b2c55a", [
        ("model.ckpt", "body/sam-3d-body-dinov3"),
        ("model_config.yaml", "body/sam-3d-body-dinov3"),
        ("assets/mhr_model.pt", "body/sam-3d-body-dinov3/assets"),
    ]),
    "yyfz233/Pi3X": ("bb1deea4d7423de5b30691739cb451a3f57dc1d5", [
        ("config.json", "pi3x"),
        ("model.safetensors", "pi3x"),
    ]),
    # "Comfy-Org/MiniMax-H3": ("4b53a35191437de05370da548e59aeabe2a5a09a", [
    #     ("diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors", "h3"),
    #     ("vae/minimax_h3_video_vae_fp16.safetensors", "h3"),
    #     ("text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors", "h3"),
    # ]),
    "drbaph/MiniMax-H3-Turbo-Lora-ComfyUI": ("bb2bc497cbaca89dadd0bcf1856eed4f8275be20", [
        ("experimental/minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors", "h3"),
    ]),
    # "MLShih/casual_exo2ego": ("9d7559ad2d4602970e6461a432d93b2cce56b49b", [
    #     ("weights/ego_adapter.safetensors", ""),
    # ]),
}


def require_download_token():
    token = get_token()
    if token:
        whoami(token=token)
    elif sys.stdin.isatty():
        login()
        token = get_token()
    if not token:
        raise SystemExit("A Hugging Face token is required. Set HF_TOKEN or run the downloader in a terminal to sign in.")

    for repo in ("facebook/sam3", "facebook/sam-3d-body-dinov3"):
        auth_check(repo, token=token)
    return token


def install_weight(repo, revision, filename, asset, token):
    target = ROOT / asset["path"]
    lock = ROOT / ".cache" / "weight-downloads" / (asset["path"] + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(lock):
        if target.is_file() and target.stat().st_size == asset["bytes"]:
            print(f"Checking {asset['path']}…", flush=True)
            if sha(target) == asset["sha256"]:
                print("Already verified.")
                return

        # A stable staging path lets the Hub resume transfers on the destination filesystem.
        staging = target.parent / f".{target.name}.download"
        print(f"Downloading {repo}/{filename}…", flush=True)
        downloaded = Path(hf_hub_download(repo, filename, revision=revision, local_dir=staging, token=token))
        print(f"Verifying {asset['path']}…", flush=True)
        if downloaded.stat().st_size != asset["bytes"] or sha(downloaded) != asset["sha256"]:
            downloaded.unlink()
            raise ValueError(f"{filename} does not match assets.json")
        downloaded.replace(target)
        shutil.rmtree(staging)
        print(f"Verified and saved {asset['path']}")


def main():
    try:
        token = require_download_token()
    except (OSError, ValueError, EOFError) as error:
        raise SystemExit(f"Could not verify Hugging Face access: {error}") from None

    files = json.loads((ROOT / "assets.json").read_text())["files"]
    inventory = {entry["path"]: entry for entry in files}
    failures = []
    for repo, (revision, locations) in SOURCES.items():
        for filename, folder in locations:
            path = Path("weights") / folder / Path(filename).name
            try:
                install_weight(repo, revision, filename, inventory[path.as_posix()], token)
            except (HfHubHTTPError, OSError, RuntimeError, ValueError, EOFError) as error:
                failures.append(path)
                print(f"Failed to download {path}: {error}", file=sys.stderr, flush=True)
    if failures:
        raise SystemExit("Still missing or unverified:\n" + "\n".join(map(str, failures)))


if __name__ == "__main__":
    main()
