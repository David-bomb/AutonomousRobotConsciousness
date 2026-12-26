from pathlib import Path
import json,hashlib,shutil
p=Path(__file__).resolve().parent;out=p/'freeze-joint';out.mkdir(exist_ok=True)
expected='e4ca1a72ef56b2c395f9c3848d4faba12b81591cb33125b122c058eab33d1080'
if (out/'seal.json').is_file():
    reg=json.loads((out/'seal.json').read_bytes());assert hashlib.sha256((out/'seal.json').read_bytes()).hexdigest()==expected
    assert all(hashlib.sha256((out/k).read_bytes()).hexdigest()==sha for k,sha in reg['files'].items());print(expected);raise SystemExit(0)
canonical=p.parent/'primary'
if (canonical/'seal.json').is_file():
    for item in canonical.iterdir():
        if item.is_file():shutil.copy2(item,out/item.name)
    assert hashlib.sha256((out/'seal.json').read_bytes()).hexdigest()==expected;print(expected);raise SystemExit(0)
# First run uses the original pre-development candidate source. Later reproductions
# restore the self-contained, already sealed copy from research-data.zip.
nomination=json.loads((p/'original-nomination.json').read_bytes())
assert hashlib.sha256((p/'topology.py').read_bytes()).hexdigest()==nomination['files']['topology.py'], 'Restore the historical freeze-joint directory from research-data.zip.'
for name in ['common.py','topology.py','joint.dll','maps.bin']:
    shutil.copy2(p/name,out/name)
(out/'weights.json').write_text(json.dumps({'name':'jointPlan'},separators=(',',':')),encoding='utf8')
reg={'candidate':'jointPlan','control':'wave4 seal 51b7192831575f572dcd726abd1e896213bf10cf9d2e13425c77dcf3c1bf3fb3','nomination':'original 96, 80 versus 78; four recovered, two lost','primary_transfer':'sequence/train first 25 per tier in predeclared hash order (100 fresh geometries); primary count physical SUCCESS, paired with frozen wave4','secondary':'guidedCert from the same original comparison will not affect the primary rollout','files':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.iterdir()) if f.is_file() and f.name!='seal.json'}};(out/'seal.json').write_text(json.dumps(reg,ensure_ascii=False,indent=2),encoding='utf8');print(hashlib.sha256((out/'seal.json').read_bytes()).hexdigest())
