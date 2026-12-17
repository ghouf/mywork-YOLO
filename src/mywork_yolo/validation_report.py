"""Create a self-contained class comparison of the three local experiments."""
import csv, statistics as st
from pathlib import Path
root=Path(__file__).resolve().parents[2]
exp=root/'experiments'
evaldir=root/'results'/'repaired_eval'
files=[evaldir/'tarkiz_v1_light_aug/val_640.csv',evaldir/'adapt_v2/val_640.csv',exp/'adapt_repaired/val_640.csv']
def load(f,source='all'):
    with f.open() as stream:
        return {r['class']:r for r in csv.DictReader(stream) if r['source']==source}
scores=[load(f) for f in files]
names=['Epoch 60','Adapted','Adapted + labels']
means=lambda which:[st.mean(float(r[which]) for r in scoreset.values()) for scoreset in scores]
assert all(sum(int(r['boxes']) for r in group.values())==5397 for group in scores)
html="""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TarkiZ · Validation audit</title>
<style>
body{font:16px/1.5 system-ui;color:#142e3c;max-width:960px;margin:auto;padding:3vw;background:#f8fbfc}
h1{font-size:clamp(24px,4vw,42px);line-height:1.1;margin-top:12px}
h2{margin-top:35px;font-size:21px}small{color:#426175}table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:.65rem;border-bottom:1px solid #d4e1e7}td:first-child,th:first-child{text-align:left}
section{overflow-x:auto} b{color:#006d62}select{padding:7px;border-radius:6px;color:inherit}
td.bar{background:linear-gradient(to right,#c0ede4 var(--w),white var(--w))}button{cursor:pointer}p{max-width:85ch}
</style>
<small>TARKIZ &nbsp; / &nbsp; CLASSROOM DETECTION &nbsp; / &nbsp; VALIDATION</small>
<h1>Does the detector work in a new classroom?</h1>
<p>All three checkpoints below use the same 851 validation images at 640 px, scored against 5,397 boxes after recovering the head-turn labels. This is a development comparison. The test split remains unused.</p>
<section><table><tr><th>Model</th><th>mAP50</th><th>mAP50–95</th></tr>"""
for i,name in enumerate(names):
    html+=f'<tr><td>{name}</td><td>{means("AP50")[i]:.2%}</td><td>{means("AP50_95")[i]:.2%}</td></tr>'
html+='''</table></section>
<h2>Results by action</h2>
<label>Metric <select onchange="document.querySelectorAll('section.detail').forEach(s=>s.hidden=s.id!==this.value)">
<option value="AP50">AP50</option><option value="AP50_95">AP50–95</option><option value="R_at_025">Recall at confidence 0.25 and IoU 0.50</option><option value="P_at_025">Precision at confidence 0.25 and IoU 0.50</option></select></label>'''
for key in ['AP50','AP50_95','R_at_025','P_at_025']:
    html+='<section class="detail" id="'+key+'" '+('hidden' if key!='AP50' else '')+'><table><tr><th>Class</th><th>Boxes</th>'+''.join('<th>'+n+'</th>' for n in names)+'</tr>'
    for label,row in scores[0].items():
        vals=[float(s[label][key]) for s in scores]
        html+=f'<tr><td>{label}</td><td>{row["boxes"]}</td>'
        for v in vals:
            num=f'{v:.2%}'
            html+=f'<td class="bar" style="--w:{num}">'+(f'<b>{num}</b>' if v==max(vals) and v else num)+'</td>'
        html+='</tr>'
    html+='</table></section>'
html+="""
<small>Bar widths use a fixed 0–100% scale. The strongest value per action is bold. Precision is shown as zero if no prediction passed the cutoff. Standing has only nine validation boxes.</small>
<h2>What changed</h2>
<p><b>Epoch 60.</b> The best original checkpoint reached 68.4% mAP50 on training images but 12.25% on the original validation set. Increasing inference size to 960 reduced validation mAP50 to 7.74%. These figures use the original labels.</p>
<p><b>Adapted.</b> Three epochs starting from the original best weights. The 1,036 frames include all 376 Kaggle 1 training images, 500 sampled SCB5 classroom images and 40 single-person images per retained Kaggle 2 action. The original balanced selection used just 31 Kaggle 1 images.</p>
<p><b>Adapted + labels.</b> Same starting weights, images and training settings. The label repair recovered 499 head-turn boxes on 77 training images in this subset. It added 514 boxes to 113 validation images in a separate copy. Each match required identical image bytes. Annotation style and incomplete labels elsewhere remain concerns.</p>
<h2>Why the original average was misleading</h2>
<p>Sleep AP50 reached 95.9% on the single-person source but only 0.03% on the wider Kaggle 1 scenes. Device-use training boxes often covered a phone and hands, whereas validation usually marked the upper body. Predictions can lose credit even when the visible action is plausible.</p>
<p>For the next evaluation, annotate full classroom frames with consistent upper-body boundaries and explicit criteria for device interaction. Include independent rooms and more standing examples. Keep the test set reserved until the labeling policy and model are fixed.</p>
</html>"""
dest=root/'docs/validation-audit.html'
dest.write_text(html,encoding='utf8')
print(dest, means('AP50'),means('AP50_95'))

