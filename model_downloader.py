"""Downloads required model files on first run."""

import os
import sys

import requests

import config


def download_file(url, dest_path, desc=""):
    """Download a file with progress display."""
    if os.path.exists(dest_path):
        return True

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    print(f"Downloading {desc or os.path.basename(dest_path)}...")
    print(f"  URL: {url}")

    try:
        resp = requests.get(url, stream=True, timeout=60)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0

        with open(dest_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded * 100 // total
                    mb = downloaded / (1024 * 1024)
                    total_mb = total / (1024 * 1024)
                    print(f"\r  {mb:.1f}/{total_mb:.1f} MB ({pct}%)", end="", flush=True)

        print(f"\n  Saved to {dest_path}")
        return True

    except Exception as e:
        print(f"\n  Failed to download: {e}")
        if os.path.exists(dest_path):
            os.remove(dest_path)
        return False


def ensure_gender_model():
    """Download gender classification model if not present.

    Returns:
        True if both files are available.
    """
    proto_ok = download_file(
        config.GENDER_PROTO_URL, config.GENDER_PROTO, "gender_deploy.prototxt"
    )
    model_ok = download_file(
        config.GENDER_MODEL_URL, config.GENDER_MODEL, "gender_net.caffemodel"
    )
    return proto_ok and model_ok


def ensure_face_landmarker():
    """Download MediaPipe face landmarker model if not present."""
    return download_file(
        config.FACE_LANDMARKER_URL, config.FACE_LANDMARKER_MODEL, "face_landmarker.task"
    )


def ensure_all_models():
    """Download all required models. Returns dict of availability."""
    status = {}
    status["face_landmarker"] = ensure_face_landmarker()
    status["gender"] = ensure_gender_model()
    # Beauty model must be trained separately or provided manually
    status["beauty"] = os.path.exists(config.BEAUTY_MODEL)
    if not status["beauty"]:
        print("\nNote: ML beauty model not found at", config.BEAUTY_MODEL)
        print("  The app will use symmetry + proportions scoring only.")
        print("  To enable ML scoring, place a trained resnet18_beauty.pth in models/")
    return status


if __name__ == "__main__":
    ensure_all_models()
