"""Short domain adaptation run using only original training groups. No test evaluation."""
import os
os.environ['YOLO_OFFLINE'] = 'true'
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
import yaml
from ultralytics import YOLO
import audit_v1
from audit_v1 import AuditValidator, ROOT

BASE = ROOT / 'dataset'
V1 = ROOT / 'experiments/tarkiz_v1_light_aug/weights/best.pt'

def make_split():
    rng = random.Random(42)
    by_class = defaultdict(list)
    paths, scb = [], []
    with (BASE / 'manifest.csv').open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            if row['split'] != 'train':
                continue
            image = BASE / 'train/images' / (row['id'] + '.jpg')
            if row['source'] == 'kaggle1':
                paths.append(image)
            elif row['source'] == 'scb5':
                scb.append(image)
            elif row['source'] == 'kaggle2':
                label = BASE / 'train/labels' / (row['id'] + '.txt')
                ids = {int(line.split()[0]) for line in label.read_text().splitlines()}
                if ids and 8 not in ids:
                    by_class[min(ids)].append(image)
    # Full classrooms plus a small replay sample of each single-person class.
    paths.extend(rng.sample(scb, 500))
    for group in by_class.values():
        paths.extend(rng.sample(group, min(40, len(group))))
    rng.shuffle(paths)
    cfg = yaml.safe_load((BASE / 'balanced/max.yaml').read_text())
    for key in ('val','test'):
        assert not set(paths).intersection(map(Path, (BASE / cfg[key]).read_text().splitlines()))
    assert len(paths) == len(set(paths)) and all(p.is_file() for p in paths)
    (BASE / 'balanced/adapt_train.txt').write_text(''.join(p.as_posix()+'\n' for p in paths))
    cfg['train'] = 'balanced/adapt_train.txt'
    dest = BASE / 'balanced/adapt.yaml'
    dest.write_text(yaml.safe_dump(cfg,sort_keys=False))
    print(f'{len(paths)} training images',flush=True)
    return dest

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--repaired',action='store_true',help='Restore head-turn labels on byte-identical SCB frames')
    args=parser.parse_args()
    data=make_split()
    if args.repaired:
        from recover_labels import main as repair
        repair()
        data=BASE/'balanced/repaired/adapt.yaml'
    if args.prepare_only:
        return
    model=YOLO(V1)
    model.train(data=str(data),resume=False,epochs=args.epochs,device=0,batch=4,
                imgsz=640,workers=2,amp=False,optimizer='AdamW',lr0=0.00035,
                lrf=0.25,warmup_epochs=0.5,seed=42,patience=0,
                hsv_h=.01,hsv_s=.25,hsv_v=.3,degrees=3,translate=.05,scale=.15,
                fliplr=.5,mosaic=0,close_mosaic=0,plots=False,save=True,
                project=str(ROOT/'experiments'),name='adapt_repaired' if args.repaired else 'adapt_v2',exist_ok=False)
    run=Path(model.trainer.save_dir)
    audit_v1.OUT = run
    metrics=YOLO(run/'weights/best.pt').val(data=str(data),validator=AuditValidator,
                project=str(run),name="audit",device=0,workers=0,batch=4,
                imgsz=640,plots=False,verbose=True)
    print(run, metrics.box.map, flush=True)

if __name__=='__main__':
    main()

