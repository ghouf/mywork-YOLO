"""Build V3 from the screened pool without modifying V1, V2 or test."""
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
import csv
import hashlib
import io
import json
import random
import zipfile
import zlib

from PIL import Image
import yaml

BASE = Path(__file__).resolve().parents[2] / "dataset"
POOL = BASE / "balanced"
OUT = BASE / "v3"
NAMES = "hand_raising look_forward reading sleep standing turn_head using_device writing".split()


def validate(boxes):
    if not boxes:
        raise ValueError("Empty annotation")
    for c, x, y, w, h in boxes:
        if c not in range(8) or not (0 < w <= 1 and 0 < h <= 1 and
                w/2-1e-6 <= x <= 1-w/2+1e-6 and h/2-1e-6 <= y <= 1-h/2+1e-6):
            raise ValueError((c, x, y, w, h))


def recover(rows):
    index = defaultdict(list)
    with zipfile.ZipFile(POOL / "sources/bow.zip") as bow:
        for info in bow.infolist():
            if "/images/" in info.filename and info.filename.endswith(".jpg"):
                index[info.CRC].append(info.filename)
        with zipfile.ZipFile(BASE / "sources/scb5.zip") as scb:
            for row in rows:
                raw = scb.getinfo(row["image"])
                added = set()
                for name in index.get(raw.CRC, []):
                    if bow.read(name) != scb.read(raw.filename):
                        continue
                    label = name.replace("/images/", "/labels/")[:-4] + ".txt"
                    for line in bow.read(label).decode("utf-8-sig").splitlines():
                        if not line.strip() or line.split()[0] != "1":
                            continue
                        x, y, w, h = map(float, line.split()[1:])
                        l, t = max(0, x-w/2), max(0, y-h/2)
                        r, b = min(1, x+w/2), min(1, y+h/2)
                        if r > l and b > t:
                            added.add((5, (l+r)/2, (t+b)/2, r-l, b-t))
                if added:
                    yield row["id"], sorted(added)


def main():
    rng = random.Random(42)
    with (BASE / "manifest.csv").open() as f:
        meta = {r["id"]: r for r in csv.DictReader(f)}
    held = {r["pixel_sha256"] for r in meta.values() if r["split"] != "train"}
    turns = dict(recover(r for r in meta.values()
                         if r["source"] == "scb5" and r["split"] == "train"))
    pools = defaultdict(list)
    with (POOL / "pool.jsonl").open() as f:
        for line in f:
            src, name, boxes, _, digest = json.loads(line)
            ids = {b[0] for b in boxes}
            if src in ("kaggle1", "scb5"):
                if meta[name]["split"] != "train" or meta[name]["pixel_sha256"] != digest:
                    raise ValueError(name)
                boxes.extend(turns.get(name, []))
            elif src == "kai" and 4 in ids:
                pass  # Use the entire frame, retaining every mapped class.
            elif src == "sojib" and 3 in ids and max(w*h for _, x, y, w, h in boxes) < .4:
                pass
            else:
                continue
            pools[src].append((name, boxes, digest))
    for rows in pools.values():
        rng.shuffle(rows)
    pools["scb5"].sort(key=lambda r: r[0] not in turns)
    OUT.mkdir(exist_ok=True)
    (OUT / ".gitignore").write_text("train/\n*.txt\n*.csv\n*.cache\n")
    for sub in ("images", "labels"):
        (OUT / "train" / sub).mkdir(exist_ok=True, parents=True)
    seen, paths, ledger = set(), [], []
    counts = {}
    for src, limit in [("kaggle1", None), ("scb5", 1200), ("kai", 300), ("sojib", 350)]:
        totals = Counter()
        rows = pools[src][:limit]
        with zipfile.ZipFile(POOL / "sources" / (src + ".zip")) if src in ("kai", "sojib") else nullcontext() as archive:
            for name, boxes, digest in rows:
                validate(boxes)
                if archive:
                    raw = archive.read(name)
                else:
                    raw = (BASE / "train/images" / (name + ".jpg")).read_bytes()
                with Image.open(io.BytesIO(raw)) as im:
                    actual = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                if actual != digest or actual in held or actual in seen:
                    raise ValueError((name, actual, digest))
                seen.add(actual)
                stem = src + "_" + digest[:24] if archive else name
                image = OUT / "train/images" / (stem + ".jpg")
                label = OUT / "train/labels" / (stem + ".txt")
                if not image.exists():
                    image.write_bytes(raw)
                elif raw != image.read_bytes():
                    raise ValueError(image)
                lines = list(dict.fromkeys(f"{c} {x:.9f} {y:.9f} {w:.9f} {h:.9f}"
                                           for c, x, y, w, h in boxes))
                label.write_text("\n".join(lines) + "\n")
                totals.update(NAMES[int(line.split()[0])] for line in lines)
                paths.append(image.as_posix())
                ledger.append((stem, src, name, digest, len(turns.get(name, []))))
        counts[src] = dict(images=len(rows), boxes=dict(totals))
        print(src, counts[src], flush=True)
    if set().union(*(set(v["boxes"]) for v in counts.values())) != set(NAMES):
        raise ValueError("Missing training class")
    valid = (POOL / "repaired/adapt_valid.txt").read_text().splitlines()
    val_counts = Counter()
    for p in map(Path, valid):
        if not p.exists() or meta[p.stem]["split"] != "valid":
            raise ValueError(p)
        labels = (p.parent.parent / "labels" / (p.stem + ".txt")).read_text()
        boxes = [[int(c), *map(float, xywh)] for c, *xywh in map(str.split, labels.splitlines())]
        validate(boxes)
        val_counts.update(NAMES[b[0]] for b in boxes)
    if len(set(valid)) != len(valid) or len(valid) != 851 or val_counts.total() != 5397:
        raise ValueError(val_counts)
    with (OUT / "sources.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "source", "original", "pixel_sha256", "added_turns"])
        writer.writerows(ledger)
    (OUT / "train.txt").write_text("\n".join(paths) + "\n")
    report = dict(train=counts, images=len(paths), recovered=sum(r[-1] for r in ledger),
                  valid=dict(val_counts))
    (OUT / "counts.json").write_text(json.dumps(report, indent=2))
    cfg = dict(path=BASE.as_posix(), train="v3/train.txt", val="balanced/repaired/adapt_valid.txt",
               nc=8, names=NAMES)
    (OUT / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(len(paths), "train images,", report["recovered"], "restored labels")


if __name__ == "__main__":
    main()
