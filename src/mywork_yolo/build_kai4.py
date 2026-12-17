"""Build a four-action classroom detector dataset solely from the Kai archive."""
import csv, hashlib, json, zipfile
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
import yaml

BASE = Path(__file__).resolve().parents[2] / 'dataset'
SRC = BASE / 'balanced/sources/kai.zip'
OUT = BASE / 'kai4'
MAP = {4:0, 2:1, 1:2, 0:3}
NAMES = ['hand_raising','look_forward','reading','writing']


def parse(z, image):
    path = image.replace('images/', 'labels/')[:-4]+'.txt'
    boxes = {}
    for row in z.read(path).decode('utf-8-sig').splitlines():
        if not row.strip():
            continue
        c,x,y,w,h = map(float,row.split())
        if c not in MAP:
            continue
        if not np.isfinite([x,y,w,h]).all():
            raise ValueError(path)
        l,t,r,b = max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2)
        if r>l and b>t:
            boxes[f'{MAP[c]} {(l+r)/2:.9f} {(t+b)/2:.9f} {r-l:.9f} {b-t:.9f}']=None
    return list(boxes)


def index():
    OUT.mkdir(exist_ok=True)
    (OUT/'.gitignore').write_text('*\n!.gitignore\n!data.yaml\n!counts.json\n')
    rows, thumbs, hashes = [], [], []
    exact = set()
    with zipfile.ZipFile(SRC) as z:
        for name in z.namelist():
            if not name.startswith('images/') or not name.endswith('.jpg'):
                continue
            labels = parse(z,name)
            if not labels:
                continue
            raw = z.read(name)
            img = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(name)
            digest = hashlib.sha256(img).hexdigest()
            if digest in exact:
                continue
            exact.add(digest)
            thumbs.append(cv2.resize(img,(80,45),interpolation=cv2.INTER_AREA))
            a = cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(32,32),interpolation=cv2.INTER_AREA)
            d = cv2.dct(a.astype(np.float32))[:8,:8]
            hashes.append(np.packbits(d>np.median(d)))
            rows.append([name,digest,[int(s[0]) for s in labels]])
            if len(rows)%2000==0:print(len(rows),flush=True)
    (OUT/'index.json').write_text(json.dumps(rows))
    np.savez(OUT/'features.npz',thumbs=thumbs,hashes=hashes)
    print('unique',len(rows),flush=True)


def preview():
    thumbs=np.load(OUT/'features.npz')['thumbs']
    features=np.array([cv2.resize(t,(12,8),interpolation=cv2.INTER_AREA) for t in thumbs],np.float32).reshape(len(thumbs),-1)
    cv2.setRNGSeed(42)
    _,ids,_=cv2.kmeans(features,48,None,(cv2.TERM_CRITERIA_MAX_ITER,40,0),3,cv2.KMEANS_PP_CENTERS)
    ids=ids.ravel()
    np.save(OUT/'clusters.npy',ids)
    grid=[]
    rows=json.loads((OUT/'index.json').read_text())
    for k in range(48):
        ix=np.where(ids==k)[0]
        counts=Counter(c for i in ix for c in rows[i][2])
        title=np.zeros((45,80,3),np.uint8)
        cv2.putText(title,f'{k} n{len(ix)}',(0,15),0,.42,(255,255,255))
        cv2.putText(title,f'h{counts[0]}',(0,35),0,.43,(50,255,200))
        grid.append(np.hstack([title,*thumbs[ix[np.linspace(0,len(ix)-1,4,dtype=int)]]]))
    cv2.imwrite(str(OUT/'views.jpg'),np.hstack([np.vstack(grid[i:i+16]) for i in range(0,48,16)]))

if __name__=='__main__':
    index()
    preview()
