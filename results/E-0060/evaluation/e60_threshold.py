"""Check the exact production threshold rule by exhaustive discrete counts."""
from pathlib import Path
import ast,hashlib,itertools,json,math
src=Path("C:/Users/David/University/Diplom/results/E-0060/training60.py")
module=ast.parse(src.read_text(encoding="utf-8-sig"))
method=next(f for f in module.body if isinstance(f,ast.FunctionDef) and f.name=="threshold")
scope={}
exec(compile(ast.Module(body=[method],type_ignores=[]),str(src),"exec"),scope)
threshold=scope["threshold"]
tested=0
for n in range(7):
    for rows in itertools.combinations_with_replacement([None,-1.,0.,.3,.7,1.],n):
        for quota in range(n+1):
            values=[r for r in rows if r is not None]
            expect=min(v for v in set([0.,*values]) if v>=0 and sum(x>v for x in values)<=quota)
            assert threshold(rows,quota)==expect,(rows,quota)
            tested+=1
out=dict(cases=tested,duplicate_quota_one=threshold([.7,.7,.3]+[None]*47,1),
         source_sha=hashlib.sha256(src.read_bytes()).hexdigest())
print(out)
path=src.parent/"evaluation/threshold-audit.json"
path.write_text(json.dumps(out,indent=2),encoding="utf-8")
