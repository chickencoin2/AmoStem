from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils


def decode_rle(rle: dict) -> np.ndarray:
    r = dict(rle)
    if isinstance(r["counts"], str):
        r["counts"] = r["counts"].encode("ascii")
    return mask_utils.decode(r).astype(bool)


def encode_rle(mask: np.ndarray) -> dict:
    r = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": [int(v) for v in r["size"]], "counts": r["counts"].decode("ascii")}


@dataclass
class Record:
    image: Path
    instances: list[dict]
    complete: bool


def load_records(roots: list[str]) -> list[Record]:
    records = []
    for root in roots:
        files = sorted(Path(root).glob("*.json"))
        if not files:
            raise FileNotFoundError(f"no annotation files in {root}")
        for f in files:
            a = json.loads(f.read_text(encoding="utf-8"))
            instances = list(a["instances"])
            for inst in instances:
                name = inst.get("category")
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(f"{f}: every instance needs a category name")
            records.append(Record(image=f.parent / a["image"], instances=instances,
                                  complete=bool(a.get("complete", True))))
    return records


def amodal_items(records: list[Record]) -> list[tuple[int, int]]:
    return [(i, j) for i, r in enumerate(records) for j, o in enumerate(r.instances)
            if o.get("amodal") is not None]


def categories(records: list[Record]) -> list[str]:
    return sorted({o["category"] for r in records for o in r.instances})
