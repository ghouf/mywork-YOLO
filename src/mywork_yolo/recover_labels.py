"""Recover missing TurnHead labels on identical SCB5 frames. Originals remain unchanged."""
from pathlib import Path
from collections import Counter, defaultdict
import csv,json,zipfile,yaml

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'dataset'
OUT=BASE/'balanced'/'repaired'
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'.gitignore').write_text('train/\nvalid/\n*.txt\n*.csv\n*.cache\n')
    meta={r['id']:r for r in csv.DictReader((BASE/'manifest.csv').open())}
    archives=zipfile.ZipFile(BASE/'balanced/sources/bow.zip')
    candidates=defaultdict(list)
    for n in archives.namelist():
        if '/images/' in n and n.endswith('.jpg'):
            candidates[archives.getinfo(n).CRC].append(n)
    scb=zipfile.ZipFile(BASE/'sources/scb5.zip')
    ledger={}
    def recover(image,split):
        if not image.stem.startswith('scb5_'):return image,0
        if image in ledger:return ledger[image][:2]
        entry=meta[image.stem]
        assert entry['split']==split
        original=entry['image']
        added=set()
        members=[]
        for n in candidates[scb.getinfo(original).CRC]:
            raw=archives.read(n)
            if raw!=scb.read(original) or raw!=image.read_bytes():continue
            members.append(n)
            matched=raw
            for line in archives.read(n.replace('/images/','/labels/')[:-4]+'.txt').decode('utf-8-sig').splitlines():
                if not line.strip() or line.split()[0]!='1':continue
                x,y,w,h=map(float,line.split()[1:])
                l,t,r,b=max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2)
                if r>l and b>t:added.add(f'5 {(l+r)/2:.9f} {(t+b)/2:.9f} {r-l:.9f} {b-t:.9f}')
        if not added:return image,0
        old=(image.parent.parent/'labels'/(image.stem+'.txt')).read_text().splitlines()
        assert all(l.split()[0] in ['0','2','7'] for l in old)
        new=OUT/split/'images'/image.name
        txt=OUT/split/'labels'/(image.stem+'.txt')
        if not new.exists():new.write_bytes(matched)
        assert new.read_bytes()==image.read_bytes()
        content='\n'.join(old+sorted(added))+'\n'
        if not txt.exists():txt.write_text(content)
        assert txt.read_text()==content
        ledger[image]=(new,len(added),members)
        return new,len(added)
    report={}
    for split in ('train','valid'):
        for sub in ('images','labels'):(OUT/split/sub).mkdir(exist_ok=True,parents=True)
    for stem in ['max','adapt']:
        cfg=yaml.safe_load((BASE/f'balanced/{stem}.yaml').read_text())
        cfg.pop('test',None) # leave original test annotations and metrics untouched
        report[stem]={}
        for key,split in [('train','train'),('val','valid')]:
            paths=(BASE/cfg[key]).read_text().splitlines()
            rows=[recover(Path(p),split) for p in paths]
            assert len(set(p for p,_ in rows))==len(paths)
            summary=dict(images=len(paths),corrected=sum(n>0 for _,n in rows),added_head_turns=sum(n for _,n in rows))
            report[stem][key]=summary
            dest=OUT/f'{stem}_{split}.txt'
            dest.write_text(''.join(p.as_posix()+'\n' for p,_ in rows))
            cfg[key]=dest.relative_to(BASE).as_posix()
        (OUT/f'{stem}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    with (OUT/'matches.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['source','updated','extra_boxes','bow_files'])
        for p,(new,n,members) in ledger.items():writer.writerow([p,new,n,','.join(members)])
    print(report)
    (OUT/'changes.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__': main()
