"""Build the static demo site (for GitHub Pages) into ./site.

site/index.html       the demo page
site/switchspeak.zip  the Python package, loaded in the browser by Pyodide
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "switchspeak"


def main(out: str = "site") -> None:
    site = ROOT / out
    site.mkdir(exist_ok=True)
    shutil.copy(PKG / "web" / "index.html", site / "index.html")
    (site / ".nojekyll").touch()
    with zipfile.ZipFile(site / "switchspeak.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(PKG.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix in {".py", ".txt", ".gz", ".html"}:
                zf.write(path, path.relative_to(PKG.parent))
    print(f"built {site} ({(site / 'switchspeak.zip').stat().st_size / 1e6:.2f} MB package)")


if __name__ == "__main__":
    main()
