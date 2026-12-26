"""Download the Amazon product datasets from Kaggle, skipping any that are already there.

  python scripts/download_data.py                    the UK store (all studies)
  python scripts/download_data.py --market us ca     the US and Canada stores (country_study2)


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
from eab.data import MARKETS


def check_kaggle() -> None:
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
    if kaggle_command() is None:
        sys.exit("The kaggle command-line tool is missing: pip install -e '.[data]'")


def kaggle_command() -> str | None:
    """The kaggle tool on the PATH, or next to this Python (a notebook kernel's PATH may lack its own venv)."""
    beside = Path(sys.executable).parent / "kaggle"
    return shutil.which("kaggle") or (str(beside) if beside.exists() else None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--market", nargs="+", default=["uk"], choices=[m.lower() for m in MARKETS],
                    help="which stores to download (default: uk)")
    ap.add_argument("--out", type=Path, help="folder for the CSV, for a single market "
                                             "(default: <data root>/raw/amazon_<market>)")
    ap.add_argument("--force", action="store_true", help="download again even if a CSV is present")
    a = ap.parse_args()
    if a.out and len(a.market) > 1:
        ap.error("--out works with one market at a time")
    paths.load_env()

    for m in a.market:
        spec = MARKETS[m.upper()]
        out = a.out or paths.raw_dir() / spec["folder"]
        existing = sorted(out.glob("*.csv")) if out.exists() else []
        if existing and not a.force:
            print(f"Already downloaded: {existing[0]}")
            continue
        check_kaggle()
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run([kaggle_command(), "datasets", "download", "-d", spec["kaggle"], "-p", str(out), "--unzip"],
                       check=True)
        for p in sorted(out.iterdir()):
            print(f"{p.name}  {p.stat().st_size / 1e6:,.0f} MB")


if __name__ == "__main__":
    main()
