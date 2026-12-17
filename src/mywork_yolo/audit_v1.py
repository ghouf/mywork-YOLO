"""Evaluate a trusted local checkpoint by split and by dataset, without using test."""
import os
os.environ['YOLO_OFFLINE']='true'
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.metrics import ap_per_class

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results'/'audit_v1'
class AuditValidator(DetectionValidator):
    def init_metrics(self,model):
        super().init_metrics(model)
        self.by_source=defaultdict(list)
        original=self.metrics.update_stats
        def record(stat):
            source=Path(stat['im_name']).name.split('_')[0]
            group={k:stat[k] for k in ['tp','conf','pred_cls','target_cls']}
            self.by_source[source].append(group)
            self.by_source['all'].append(group)
            original(stat)
        self.metrics.update_stats=record

    def get_stats(self):
        with (OUT/f'{self.args.split}_{self.args.imgsz}.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['source','images','class','boxes','AP50','AP50_95','P_at_025','R_at_025','predictions_at_025'])
            for source,items in sorted(self.by_source.items()):
                a={k:np.concatenate([i[k] for i in items]) for k in items[0]}
                *_,ap,ids=ap_per_class(**a,plot=False,names=self.names)[:7]
                for j,k in enumerate(ids):
                    idx=(a['pred_cls']==k)&(a['conf']>=0.25)
                    tp=int(a['tp'][idx,0].sum())
                    n=int((a['target_cls']==k).sum())
                    writer.writerow([source,len(items),self.names[k],n,round(ap[j,0],5),round(ap[j].mean(),5),round(tp/max(1,idx.sum()),4),round(tp/n,4),idx.sum()])
        return super().get_stats()

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['train','val'],default='val')
    p.add_argument('--size',type=int,default=640)
    args=p.parse_args()
    model=YOLO(ROOT/'experiments/tarkiz_v1_light_aug/weights/best.pt')
    print('Saved epoch',model.ckpt['epoch']+1,flush=True)
    model.val(validator=AuditValidator,data=str(ROOT/'dataset/balanced/max.yaml'),
              project=str(OUT),name=f'{args.split}_{args.size}',exist_ok=True,
              device=0,batch=4,workers=0,plots=False,verbose=True,split=args.split,imgsz=args.size)
