"""Verify the frozen E89 split and D4 road fingerprints independently of the author's NumPy implementation."""
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
BR=HERE.parent
R=BR.parent
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]
def fingerprint(grid):
    p=[(x,y) for y,s in enumerate(grid) for x,t in enumerate(s) if t!="#"]
    x0=min(x for x,y in p);x1=max(x for x,y in p)
    y0=min(y for x,y in p);y1=max(y for x,y in p)
    matrix=[[int(ch!="#") for ch in row[x0:x1+1]] for row in grid[y0:y1+1]]
    keys=[]
    for _ in range(4):
        for m in (matrix,[r[::-1] for r in matrix]):
            keys.append(str((len(m),len(m[0]))).encode()+b"/"+bytes(v for row in m for v in row))
        matrix=[list(a) for a in zip(*matrix)][::-1]
    return hashlib.sha256(min(keys)).hexdigest()

def main():
    out=BR/"runs/LR-LOCK"
    train=R/"E-0020/train-t01/train.jsonl";dev=R/"E-0018/data/dev.jsonl"
    labels=R/"E-0041/runs/Y01L/labels.jsonl";roles=R/"E-0041/runs/Y-SPLIT0/split.json";weight=R/"E-0041/runs/Y05/frozen.pt"
    fixed={train:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
           dev:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
           labels:"87501d22495b31f995a2e8dff2998bbe3e97a529563d865786826dffe44b8b69",
           roles:"bc3c8fb42dc37346a44915395a7a49d057f4e78b5144edda08ffc1a3f56a2d5d",
           weight:"a1317dfd93dbd5bedc4402d676724a02170244384c425cec638f39e7c859ec9a"}
    assert all(sha(k)==v for k,v in fixed.items())
    maps=rows(train); development=rows(dev); sources=read(roles)
    selected=read(out/"split.json")
    result=read(out/"result.json")
    assert result["split"]==sha(out/"split.json") and result["fingerprints"]==sha(out/"fingerprints.json")
    fingerprint_list=read(out/"fingerprints.json")
    by_name={v["name"]:(v["role"],v["geometry"]) for v in fingerprint_list}
    assert len(by_name)==len(fingerprint_list)
    checked=0
    for role,base,start,n in (("fit","fit",0,96),("rl","fit",96,80),("tune","tune",0,10),("held","held",0,20)):
        allow=set(sources[base])
        for family in selected[role]:
            pool=[i for i,z in enumerate(maps) if z["name"] in allow and z["family"]==family]
            ids=sorted(pool,key=lambda i:hashlib.sha256(("89001/"+maps[i]["name"]).encode()).digest())[start:start+n]
            assert len(ids)==n and ids==selected[role][family]
            for i in ids:
                assert by_name[maps[i]["name"]]==(role,fingerprint(maps[i]["grid"]))
                checked+=1
    for case in development:
        assert by_name[case["name"]]==("dev",fingerprint(case["grid"]))
    assert len(development)==100 and checked==2060 and len(by_name)==checked+len(development)
    assert len({h for _,h in by_name.values()})==len(by_name)
    payload=dict(roles=result["sizes"],fingerprints=len(by_name),collisions=0,split_sha256=result["split"],all_primary_pins_match=True)
    with (HERE/"LR-LOCK-audit.json").open("x",encoding="utf-8") as file:
        json.dump(payload,file,indent=2)
    print(json.dumps(payload))
if __name__=="__main__":
    main()
