#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

python - <<'PY'
from pathlib import Path

from PIL import Image, ImageChops

output = Path("output/plots/cropped")
output.mkdir(exist_ok=True)
for source in Path("output/plots").glob("*.png"):
    with Image.open(source) as image:
        rgb = image.convert("RGB")
        background = Image.new("RGB", rgb.size, "white")
        bounds = ImageChops.difference(rgb, background).getbbox()
        if bounds:
            rgb.crop(bounds).save(output / "{}-crop.png".format(source.stem))
PY