"""
Downloads the RAVDESS dataset.

Preferred method (Colab / Kaggle API):
    python -m src.data.download --method kaggle

Fallback (direct Zenodo ZIP — no API key needed, ~25 GB):
    python -m src.data.download --method zenodo
"""

import argparse
import os
import zipfile
from pathlib import Path


def _kaggle(raw_dir: Path) -> None:
    """Download via kaggle CLI — requires ~/.kaggle/kaggle.json."""
    try:
        import kaggle  # noqa: F401
    except ImportError:
        raise EnvironmentError(
            "kaggle package not installed. Run: pip install kaggle\n"
            "Then place your kaggle.json at ~/.kaggle/kaggle.json"
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    print("Downloading RAVDESS from Kaggle …")
    os.system(
        f"kaggle datasets download -d uwrfkaggler/ravdess-emotional-speech-audio "
        f"--unzip -p {raw_dir}"
    )
    print(f"Done — files saved to {raw_dir}")


def _zenodo(raw_dir: Path) -> None:
    """
    Download the 24 per-actor ZIPs from Zenodo record 1188976.
    Each ZIP is ~1 GB; total ~25 GB.
    """
    import requests
    from tqdm import tqdm

    BASE = "https://zenodo.org/record/1188976/files"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for actor in range(1, 25):
        filename = f"Audio_Speech_Actors_{actor:02d}-{actor:02d}.zip"
        url = f"{BASE}/{filename}?download=1"
        dest = raw_dir / filename

        if dest.exists():
            print(f"  {filename} already downloaded, skipping.")
        else:
            print(f"  Downloading {filename} …")
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                with open(dest, "wb") as f, tqdm(
                    total=total, unit="B", unit_scale=True, desc=filename
                ) as bar:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))

        print(f"  Extracting {filename} …")
        with zipfile.ZipFile(dest, "r") as z:
            z.extractall(raw_dir)

    print(f"All actors extracted to {raw_dir}")


def download(raw_dir: Path, method: str = "kaggle") -> None:
    if method == "kaggle":
        _kaggle(raw_dir)
    elif method == "zenodo":
        _zenodo(raw_dir)
    else:
        raise ValueError(f"Unknown method '{method}'. Choose 'kaggle' or 'zenodo'.")


if __name__ == "__main__":
    from config import cfg  # noqa: E402  (project root on sys.path via -m)

    p = argparse.ArgumentParser()
    p.add_argument("--method", default="kaggle", choices=["kaggle", "zenodo"])
    p.add_argument("--raw_dir", default=str(cfg.data.raw_dir))
    args = p.parse_args()

    download(Path(args.raw_dir), args.method)
