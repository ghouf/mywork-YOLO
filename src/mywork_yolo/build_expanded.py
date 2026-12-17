"""Add screened, student-level training data to the frozen V3 lists."""
import csv, hashlib, io, json, zipfile, random
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np
import yaml
from PIL import Image
from build_v3 import BASE, NAMES, validate

OUT = BASE / "expanded"
SRC = BASE / "balanced/sources"
V3 = BASE / "v3"


def signatures(im):
    thumb = np.asarray(im.convert("L").resize((32,32), Image.Resampling.BILINEAR), np.float32)
    for arr in (thumb, thumb[:, ::-1]):
        d = cv2.dct(arr)[:8,:8]
        yield int.from_bytes(np.packbits(d > np.median(d)).tobytes(), "big")


def labels(z, name):
    return [(int(c), *map(float, xy)) for c,*xy in map(str.split, z.read(name).decode("utf-8-sig").splitlines()) if xy]


def candidates(zips):
    z = zips["sym"]
    imgs = {Path(n).stem:n for n in z.namelist() if "/raw/images/" in n and not n.endswith("/")}
    for n in z.namelist():
        if "/raw/labels/" not in n or Path(n).stem not in imgs:
            continue
        bs = labels(z,n)
        if not any(b[0] in (3,4) for b in bs):
            continue
        yield "sym", imgs[Path(n).stem], [({2:0,3:6,4:3}[c],*box) for c,*box in bs if c in (2,3,4)], None

    z = zips["beh5"]
    used = set()
    for n in z.namelist():
        if "/train/labels/" not in n or not n.endswith(".txt"):
            continue
        key = Path(n).stem.split(".rf.")[0]
        if key in used:
            continue
        used.add(key)
        bs = labels(z,n)
        phones = []
        for c,x,y,w,h in bs:
            if c != 0:
                continue
            parents = [(6,a,b,u,v) for k,a,b,u,v in bs if k in (1,10)
                       and abs(x-a) <= u/2 and abs(y-b) <= v/2
                       and u*v > 2*w*h and v >= .085 and u >= .045]
            if len(parents) != 1:
                break
            phones.append(parents[0])
        else:
            if phones and len(set(phones)) == len(phones):
                other = [({4:0,8:3,11:7}[c],*box) for c,*box in bs if c in (4,8,11)]
                yield "beh5", n.replace("/labels/","/images/")[:-4]+".jpg", phones+other, None

    with (BASE/"balanced/pool.jsonl").open() as f:
        for src,name,boxes,size,digest in map(json.loads,f):
            if src not in ("kai","sojib") or max(b[3]*b[4] for b in boxes) >= .4:
                continue
            target = 4 if src=="kai" else 3
            if sum(b[0]==target for b in boxes) >= len(boxes)*.1:
                yield src,name,boxes,digest


def clean(boxes):
    result = []
    for c,x,y,w,h in boxes:
        if not np.isfinite([x,y,w,h]).all():
            return []
        l,t,r,b = max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2)
        if min(r-l,b-t) < .012 or (r-l)*(b-t) < .95*w*h:
            return []
        box = (c,(l+r)/2,(t+b)/2,r-l,b-t)
        if box in result:
            continue
        for k,a,d,u,v in result:
            overlap = max(0,min(r,a+u/2)-max(l,a-u/2))*max(0,min(b,d+v/2)-max(t,d-v/2))
            if overlap > .65*((r-l)*(b-t)+u*v-overlap):
                return []
        result.append(box)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    (OUT/".gitignore").write_text("*\n!.gitignore\n!counts.json\n!data.yaml\n")
    for sub in ("images","labels"):
        (OUT/"train"/sub).mkdir(parents=True,exist_ok=True)
    old = (V3/"train.txt").read_text().splitlines()
    assert len(old)==2226
    seen = {r["pixel_sha256"] for r in csv.DictReader((V3/"sources.csv").open())}
    hold, train = [], []
    for r in csv.DictReader((BASE/"manifest.csv").open()):
        if r["split"]=="train":
            continue
        seen.add(r["pixel_sha256"])
        with Image.open(BASE/r["split"]/"images"/(r["id"]+".jpg")) as im:
            hold.extend(signatures(im))
    for path in old:
        with Image.open(path) as im:
            train.extend(signatures(im))
    print("Fingerprints ready",flush=True)
    zips = {s:zipfile.ZipFile(SRC/(s+".zip")) for s in ("sym","beh5","kai","sojib")}
    skipped = Counter()
    added = []
    counts = defaultdict(Counter)
    reject = OUT/"exclude.txt"
    excluded = set(reject.read_text(encoding="utf-8-sig").splitlines()) if reject.exists() else set()
    for src,name,boxes,expected in candidates(zips):
        if expected in seen:
            continue
        boxes = clean(boxes)
        if not boxes:
            skipped["geometry_or_conflict"] += 1
            continue
        validate(boxes)
        raw = zips[src].read(name)
        with Image.open(io.BytesIO(raw)) as im:
            if im.getexif().get(274,1)!=1 or im.format!="JPEG":
                skipped["orientation_or_format"] += 1
                continue
            digest = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
            if expected and digest!=expected:
                raise ValueError(name)
            if digest in seen:
                skipped["exact"] += 1
                continue
            sig,flip = signatures(im)
        if any((sig^h).bit_count()<=8 for h in hold) or any((sig^h).bit_count()<=5 for h in train):
            skipped["near_duplicate"] += 1
            continue
        seen.add(digest)
        train.extend((sig,flip))
        stem = src+"_"+digest[:24]
        if stem in excluded:
            skipped["visual_review"] += 1
            continue
        img = OUT/"train/images"/(stem+".jpg")
        lab = OUT/"train/labels"/(stem+".txt")
        if not img.exists():
            img.write_bytes(raw)
        assert img.read_bytes()==raw
        lab.write_text("".join(f"{c} {x:.9f} {y:.9f} {w:.9f} {h:.9f}\n" for c,x,y,w,h in boxes))
        added.append((img.as_posix(),src,name,digest))
        counts[src].update(NAMES[b[0]] for b in boxes)
    print({s:dict(v) for s,v in counts.items()},skipped,flush=True)
    publish(old, added, counts, skipped)


def publish(old, added, counts, skipped):
    paths = old+[a[0] for a in added]
    totals = Counter()
    frames = Counter()
    assert len(paths)==len(set(paths))
    for p in map(Path,paths):
        assert p.is_file()
        lines=(p.parent.parent/"labels"/(p.stem+".txt")).read_text().splitlines()
        boxes = [(int(c),*map(float,xy)) for c,*xy in map(str.split,lines)]
        validate(boxes)
        totals.update(NAMES[b[0]] for b in boxes)
        frames.update(set(NAMES[b[0]] for b in boxes))
    with (OUT/"sources.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["image","source","original","pixel_sha256"])
        writer.writerows(added)
    cfg = yaml.safe_load((V3/"data.yaml").read_text())
    assert cfg["names"]==NAMES
    cfg["train"]="expanded/train.txt"
    (OUT/"train.txt").write_text("\n".join(paths)+"\n")
    (OUT/"data.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    report=dict(images=len(paths),annotations=totals,frames=frames,added_images=Counter(r[1] for r in added),added_boxes=counts,excluded=skipped)
    (OUT/"counts.json").write_text(json.dumps(report,indent=2))
    print(len(paths),totals,frames)

if __name__=="__main__":
    main()
