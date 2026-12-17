"""Compare V2 and expanded epoch 10 on classroom frames from repaired validation."""
from pathlib import Path
import csv
import numpy as np
import audit_v1 as audit
from ultralytics.utils.metrics import ap_per_class
from ultralytics import YOLO

class Classroom(audit.AuditValidator):
    def get_stats(self):
        samples=self.by_source["kaggle1"]+self.by_source["scb5"]
        assert len(samples)==703
        data={k:np.concatenate([s[k] for s in samples]) for k in samples[0]}
        *_,ap,ids=ap_per_class(**data,plot=False,names=self.names)[:7]
        print("Classroom",audit.OUT.name,ap[:,0].mean(),ap.mean(),flush=True)
        with (audit.OUT/"classroom.csv").open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow(["class","boxes","AP50","AP50_95","confidence","precision","recall","TP","FP"])
            for i,k in enumerate(ids):
                n=int(sum(data["target_cls"]==k))
                for conf in [.05,.10,.15,.20,.25,.35,.5]:
                    idx=(data["pred_cls"]==k)&(data["conf"]>=conf)
                    tp=int(data["tp"][idx,0].sum())
                    w.writerow([self.names[k],n,round(ap[i,0],5),round(ap[i].mean(),5),conf,round(tp/max(1,idx.sum()),4),round(tp/n,4),tp,idx.sum()-tp])
        return super().get_stats()

if __name__=="__main__":
    for run,weight in [("adapt_v2","best"),("tarkiz_expanded","epoch_010")]:
        audit.OUT=audit.ROOT/"results/classroom_compare"/run
        audit.OUT.mkdir(exist_ok=True,parents=True)
        model=YOLO(audit.ROOT/f"experiments/{run}/weights/{weight}.pt")
        model.val(validator=Classroom,data=str(audit.ROOT/"dataset/expanded/data.yaml"),project=str(audit.OUT),name="validation",exist_ok=True,device=0,batch=4,workers=0,plots=False,verbose=False,imgsz=640)

