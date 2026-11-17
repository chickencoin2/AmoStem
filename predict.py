from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VISIBLE_COLOR = (200, 200, 0)
HIDDEN_COLOR = (0, 0, 230)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="End-to-end prediction with AmoStem")
    p.add_argument("--weights", required=True, help="AmoStem weights written by train.py")
    p.add_argument("--input", required=True, help="image file or folder of images")
    p.add_argument("--out", default="results")
    p.add_argument("--prompt", default="stem", help="category name to find, as used in training")
    p.add_argument("--det-threshold", type=float, default=0.5, help="score threshold of SAM3 detection")
    p.add_argument("--mask-threshold", type=float, default=0.5, help="probability threshold of amodal masks")
    p.add_argument("--no-vis", action="store_true", help="skip overlay images")
    return p.parse_args()


def list_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def overlay(image_bgr: np.ndarray, pairs: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    out = image_bgr.astype(np.float32)
    for visible, amodal in pairs:
        for mask, color in ((visible, VISIBLE_COLOR), (amodal & ~visible, HIDDEN_COLOR)):
            out[mask] = 0.45 * out[mask] + 0.55 * np.asarray(color, np.float32)
    return out.clip(0, 255).astype(np.uint8)


def main() -> None:
    args = parse_args()
    import cv2

    from amostem.data import encode_rle
    from amostem.model import load_amostem

    images = list_images(Path(args.input))
    if not images:
        raise FileNotFoundError(f"no images found in {args.input}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    net = load_amostem(args.weights, det_threshold=args.det_threshold)

    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            print(f"skip unreadable image {path}", flush=True)
            continue
        dets = net.predict(img, args.prompt)
        instances, masks = [], []
        for d in dets:
            amodal = d.amodal_prob > args.mask_threshold
            instances.append({"category": args.prompt, "score": round(d.score, 4),
                              "visible": encode_rle(d.visible),
                            "amodal": encode_rle(amodal)})
            masks.append((d.visible, amodal))
        h, w = img.shape[:2]
        record = {"image": path.name, "height": h, "width": w, "instances": instances}
        (out_dir / f"{path.stem}.json").write_text(json.dumps(record), encoding="utf-8")
        if not args.no_vis:
            cv2.imwrite(str(out_dir / f"{path.stem}.png"), overlay(img, masks))
        print(f"{path.name}: {len(instances)} {args.prompt}", flush=True)


if __name__ == "__main__":
    main()
