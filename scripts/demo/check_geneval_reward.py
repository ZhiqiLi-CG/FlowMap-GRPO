"""Check local GenEval assets and GPU inference before launching GRPO."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flow_grpo.rewards import geneval_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image", help="Optional image; otherwise check with a blank image")
    parser.add_argument("--metadata", help="JSON metadata file for the image")
    args = parser.parse_args()
    if bool(args.image) != bool(args.metadata):
        parser.error("--image and --metadata must be supplied together")
    image = Image.open(args.image).convert("RGB") if args.image else Image.new("RGB", (512, 512), "white")
    metadata = json.loads(Path(args.metadata).read_text()) if args.metadata else {
        "tag": "colors", "prompt": "a photo of a red car",
        "include": [{"class": "car", "count": 1, "color": "red"}],
    }
    scorer = geneval_score(args.device)
    scores, accuracy, strict_accuracy, _, _ = scorer([image], [metadata["prompt"]], [metadata], only_strict=False)
    assert np.isfinite(scores).all(), scores
    print(json.dumps(dict(reward=scores, accuracy=accuracy, strict_accuracy=strict_accuracy)))
    print("GenEval detector/CLIP loaded and scoring completed. A blank image may score zero.")


if __name__ == "__main__":
    main()
