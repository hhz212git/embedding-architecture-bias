"""Download the Amazon UK products dataset from Kaggle unless it is already there.

Credentials: KAGGLE_API_TOKEN (kaggle.com -> Settings -> API -> Generate New Token;
needs kaggle>=1.8) in the environment or the repo's .env file, a token saved at
~/.kaggle/access_token, or the older kaggle.json at ~/.kaggle/kaggle.json.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from eab import paths

DATASET = "asaniczka/amazon-uk-products-dataset-2023"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, help="folder for the CSV (default: <data root>/raw/amazon_uk)")
    ap.add_argument("--force", action="store_true", help="download again even if a CSV is present")
    a = ap.parse_args()
    paths.load_env()

    out = a.out or paths.raw_dir() / "amazon_uk"
    existing = sorted(out.glob("*.csv")) if out.exists() else []
    if existing and not a.force:
        print(f"Already downloaded: {existing[0]}")
        return

    home = Path("~/.kaggle").expanduser()
    has_creds = (
        os.environ.get("KAGGLE_API_TOKEN")
        or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
        or (home / "access_token").exists()
        or (home / "kaggle.json").exists()
    )
    if not has_creds:
        sys.exit("No Kaggle credentials. Add KAGGLE_API_TOKEN to the .env file in the repo root "
                 "(copy .env.example), or save the token at ~/.kaggle/access_token.")
    if shutil.which("kaggle") is None:
        sys.exit("The kaggle command-line tool is missing: pip install -e '.[data]'")

    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", DATASET, "-p", str(out), "--unzip"], check=True)
    for p in sorted(out.iterdir()):
        print(f"{p.name}  {p.stat().st_size / 1e6:,.0f} MB")


if __name__ == "__main__":
    main()
