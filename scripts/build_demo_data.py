"""Copy a selection of example scenes into docs/scenes/ for the web demo.

Only test-split scenes, never seen during training. Scenes showing children or private moments
are left out on purpose. Depth maps are converted to 8-bit grey JPEGs (near = bright) and the
scene files keep only what the page draws.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC, DST = ROOT / "data" / "scenes", ROOT / "docs" / "scenes"
KEEP = [475658, 34810, 552052, 385704, 139932, 185351, 78985, 137622, 333302, 265253, 483374,
        525849, 92001, 214274, 263664, 476947, 575826, 198169]
WORDS = ["left", "right", "front", "behind"]


def main():
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    index = []
    for sid in KEEP:
        s = json.load(open(SRC / str(sid) / "scene.json"))
        d = DST / str(sid)
        d.mkdir()
        shutil.copy(SRC / str(sid) / "image.jpg", d / "image.jpg")
        for tag in ("zoe", "marigold"):
            p = SRC / str(sid) / f"depth_{tag}.png"
            if p.exists():
                q = np.asarray(Image.open(p)).astype(float) / 65535
                Image.fromarray(((1 - q) * 255).round().astype(np.uint8)).save(d / f"depth_{tag}.jpg", quality=82)
        w, h = s["size"]
        objs = []
        for o in s["objects"]:
            cx, _ = o["center"]
            z = o["depth_avg"]
            objs.append({"polygons": o["polygons"], "center": o["center"], "orientation": o["orientation"],
                         "depth": round(o["depth_median"], 2),
                         "top": [round((cx - w / 2) / (w / 2) * z, 3), round(z, 3)]})
        preds = {}
        for order in ("01", "10"):
            for view in ("ego", "exo"):
                preds[f"{order}_{view}"] = [s["predictions"][f"{order}_{w_}"][f"dualhead_bert_{view}"] for w_ in WORDS]
        out = {"id": sid, "size": s["size"], "relations": s["relations"], "captions": s["captions"],
               "objects": objs, "predictions": preds,
               "depth": [t for t in ("zoe", "marigold") if (d / f"depth_{t}.jpg").exists()]}
        json.dump(out, open(d / "scene.json", "w"), separators=(",", ":"))
        index.append(sid)
    json.dump(index, open(DST / "index.json", "w"))
    total = sum(f.stat().st_size for f in DST.rglob("*") if f.is_file())
    print(len(index), "scenes,", round(total / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
