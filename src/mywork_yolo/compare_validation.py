from pathlib import Path
import audit_v1 as audit
from ultralytics import YOLO
def evaluate(run):
    weights=audit.ROOT/'experiments'/run/'weights/best.pt'
    audit.OUT=audit.ROOT/'results'/'repaired_eval'/run
    # Shared export location for the audit callback, independent of the run.
    net=YOLO(weights)
    print('Evaluating',run,'epoch',net.ckpt.get('epoch',-1)+1,flush=True)
    metrics=net.val(validator=audit.AuditValidator, data=str(audit.ROOT/'dataset/balanced/repaired/adapt.yaml'),
                    project=str(audit.OUT),name='validation',exist_ok=True,device=0,
                    batch=4,workers=0,plots=False,verbose=False,imgsz=640)
    print(run,metrics.box.map50,metrics.box.map,flush=True)
if __name__=='__main__':
    for run in ('tarkiz_v1_light_aug','adapt_v2'):
        evaluate(run)

