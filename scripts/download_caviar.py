#!/usr/bin/env python3
"""
Download CAVIAR dataset (videos + XML annotations) from the NeSyA bundle.

Source: nesya/caviar  (https://github.com/nmanginas/nesya/tree/main/nesya/caviar)
Mirror: https://users.iit.demokritos.gr/~nkatz/caviar_videos.zip

The bundle ships 17 .mpg videos + the matching XML annotation files.
``spgt.xml`` is included but the matching ``Split.mpg`` is missing upstream;
``examples/CAVIAR/data.py`` adds ``spgt:0`` to its REMOVE_KEYS so this missing
video does not affect the loader.  This matches the NeSyA-aligned evaluation
setup; downloading from any other source is unnecessary.
"""

import shutil
import urllib.request
from pathlib import Path


CAVIAR_URL = "https://users.iit.demokritos.gr/~nkatz/caviar_videos.zip"


def main() -> None:
    cache_path = Path.home() / ".cache" / "caviar_raw"
    cache_path.mkdir(parents=True, exist_ok=True)
    zip_path = cache_path / "caviar.zip"

    if not zip_path.exists():
        print(f"Downloading CAVIAR from {CAVIAR_URL} ...")
        try:
            urllib.request.urlretrieve(CAVIAR_URL, zip_path)
            print(f"  Saved to {zip_path}")
        except Exception as e:
            print(f"  FAILED: {e}")
            return

    extracted = cache_path / "caviar_videos"
    if not extracted.exists():
        print(f"Extracting to {extracted} ...")
        shutil.unpack_archive(str(zip_path), str(cache_path))
        print("  Done.")
    else:
        print(f"Already extracted at {extracted}")

    print(f"\nCAVIAR data ready at: {extracted}")


if __name__ == "__main__":
    main()
