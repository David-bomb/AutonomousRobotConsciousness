"""Reconstruct the search schedule from public rows and refilter full T01 witnesses independently."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import sys
from audit_cw00 import passes
from check_worlds import forced_history,static
from reference86 import OFF,address,distances,neighbors,points,sensors

HERE=Path(__file__).resolve().parent
BR=HERE.parent
RESULTS=BR.parent
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def normalize(obs):
    v=dict(obs)
    for k in ("memory","window","position"):
        v[k]=tuple(v[k])
    if v["last_move"] is not None:
        v["last_move"]=OFF.index(tuple(v["last_move"]))
    return v
def load_names(role,per_family):
    index=RESULTS/"E-0047/runs/J01/index.jsonl"
    assert sha(index)=="13e480f67f16959bec713f60c67659df494554781ff2e0fe3fdf908fd6bd812c"
    groups=defaultdict(list)
    for line in index.read_bytes().splitlines():
        s=json.loads(line)
        if s["role"]==role:
            groups[s["family"]].append((s["name"],s["moves"]))
    stripes=[sorted(g,key=lambda z:hashlib.sha256(("86001/"+z[0]).encode()).digest())[:per_family] for fam,g in sorted(groups.items())]
    idx=dict(z for stripe in zip(*stripes) for z in stripe)
    source=RESULTS/"E-0020/train-t01/train.jsonl"
    assert sha(source)=="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    found={}
    for line in source.read_bytes().splitlines():
        r=json.loads(line)
        if r["name"] in idx:
            found[r["name"]]=r
    assert set(idx)==set(found)
    return idx,found

def candidates(v,budget):
    rows=v["memory"];x,y=v["position"];goal=x+v["dx"],y+v["dy"]
    rng=random.Random(int.from_bytes(hashlib.sha256(json.dumps([86002,list(rows),x,y,*goal],separators=(",",":")).encode()).digest()[:8],"little"))
    stride=len(rows[0])+2
    s0=0;free=[]
    for j,row in enumerate(rows):
        for i,k in enumerate(row):
            bit=1<<(j*stride+i)
            if k=="?" and (i,j)!=goal:
                free.append((i,j,bit))
            elif k!="#":
                s0|=bit
    maximum=s0|sum(t[2] for t in free);rng.shuffle(free)
    free.sort(key=lambda t:max(abs(t[0]-x),abs(t[1]-y)))
    boards=set();nodes=0
    for node in range(1,budget+1):
        path=bin(node)[3:]
        if len(path)>len(free):
            break
        lo=s0;hi=maximum
        for (_,_,bit),k in zip(free,path):
            if k=="1":lo|=bit
            else:hi^=bit
        n=maximum.bit_length()
        sample=rng.getrandbits(n)
        if node%3==1:sample|=rng.getrandbits(n)
        if node%3==2:sample&=rng.getrandbits(n)
        boards.update((lo,hi,lo|((hi^lo)&sample)))
        nodes+=1
    def unpack(bits):
        chars=[list(row) for row in rows]
        chars[goal[1]][goal[0]]="B"
        for i,j,bit in free:
            chars[j][i]="." if bits&bit else "#"
        return tuple("".join(row) for row in chars)
    return nodes,[unpack(b) for b in sorted(boards)]

@lru_cache(maxsize=256)
def sensor_cache(board,p):
    return sensors(board,p)
@lru_cache(maxsize=256)
def dist_cache(board,target):
    b,=points(board,"B")
    return distances(board,[target],None if b==target else b)
def shortest(board,p,t):
    d=dist_cache(board,t)
    if p not in d or p==t:
        return 0
    return sum(1<<i for i,q in neighbors(board,p) if d.get(q)==d[p]-1)
def mask_union(masks):
    result=0
    for m in masks:result|=m
    return result
def main(tag):
    root=BR/"runs"/tag
    report=read(root/"result.json")
    role,amount=("tune",2) if tag=="CW01" else ("held",8)
    idx,cases=load_names(role,amount)
    assert list(idx)==report["map_names_planned"]
    combined=Counter(); labels=Counter(); hist_cert=Counter(); predicates=Counter(); cases_seen=set()
    groups=defaultdict(list)
    file=root/"queries.jsonl"
    for line in file.read_bytes().splitlines():
        q=json.loads(line)
        groups[q["name"],tuple(q["prefix"]),q["budget"]].append(q)
    for (name,prefix,budget),queries in groups.items():
        case=cases[name]
        board=tuple(row.replace("A",".") for row in case["grid"])
        origin,=points(case["grid"],"A")
        assert list(prefix) in ([],list(map(int,idx[name][:min(5,max(0,len(idx[name])-1))])))
        history,status=forced_history(board,origin,case["fuel"],case["health"],prefix)
        assert status=="RUNNING"
        v=history[-1];p=v["position"];actual_vals=v["fuel_distance"],v["repair_distance"]
        target_list=[("B",points(board,"B")[0])]
        for k in "FR":
            sites=points(board,k)
            if sites:
                target_list.append((k,min(sites,key=lambda q:(max(abs(q[0]-p[0]),abs(q[1]-p[1])),q[1],q[0]))))
        assert [(r["address_kind"],tuple(r["address"])) for r in queries]==target_list[:len(queries)]
        nodes, completions=candidates(v,budget)
        full=[(w,sensor_cache(w,p)) for w in completions]
        cases_seen.add(name)
        for q in queries:
            target=tuple(q["address"])
            saved=q["result"]
            assert normalize(q["observation"])==v and q["family"]==case["family"] and q["at_address"]==(target==p)
            assert saved["nodes"]==nodes and saved["boards"]==len(full)
            for w,sig in full:
                m=shortest(w,p,target)
                assert not (m & saved["universal_no"]) and not (saved["universal_yes"]&~m)
            states={}
            for mode,s in saved["modes"].items():
                masks=[shortest(w,p,target) for w,sig in full if passes(mode,actual_vals,sig)]
                valid=set(masks)-{0}; states[mode]=valid
                assert len(masks)==s["accepted"] and masks.count(0)==s["unreachable_or_at_address"]
                assert sorted(valid)==s["distinct_sets"] and mask_union(valid)==s["yes_mask"]
                assert mask_union([255^m for m in valid])==s["no_mask"]
                strong=any((a&b)==0 for a,b in combinations(valid,2))
                kind="strong" if strong else "weak" if len(valid)>1 else "no_pair"
                assert kind==s["kind"] and len(s["pair"])==(0 if kind=="no_pair" else 2)
                labels[mode+"."+kind]+=1
                for m,w,reported in s["pair"]:
                    w=tuple(w)
                    sig,(d,mask)=static(w,v,target,real_start=True)
                    assert w in completions and list(sig)==reported and passes(mode,actual_vals,sig)
                    assert d and m==mask and m in valid
                    combined["world_certificates"]+=1
                if s["pair"]:
                    a,b=[entry[0] for entry in s["pair"]];assert a!=b and bool(a&b)==(kind=="weak")
            witness=saved["modes"]["both"]
            same=[]
            for (m,w,sig),receipt in zip(witness["pair"],q["same_history_both"],strict=True):
                test,term=forced_history(tuple(w),origin,case["fuel"],case["health"],prefix)
                ok=test==history and status==term;assert ok==receipt["same"]
                if not ok:
                    pos=next(i for i,(l,r) in enumerate(zip(test,history)) if l!=r)
                    assert receipt["first_difference"]==pos and test[pos][receipt["field"]]!=history[pos][receipt["field"]]
                same.append(ok)
            if same:
                hist_cert[witness["kind"]+(".same" if all(same) else ".history_differs")]+=1
            predicates["R_rejects_after_F"]+=saved["modes"]["F"]["accepted"]>witness["accepted"]
            predicates["R_changes_reachable_masks_after_F"]+=states["F"]!=states["both"]
            predicates["F_rejects_after_R"]+=saved["modes"]["R"]["accepted"]>witness["accepted"]
            predicates["F_changes_reachable_masks_after_R"]+=states["R"]!=states["both"]
            combined.update(queries=1,board_address_checks=len(full))
    assert all(report["counts"].get(k,0)==v for k,v in labels.items())
    assert combined["queries"]==report["counts"]["queries"]
    assert predicates["R_rejects_after_F"]==report["counts"].get("F_admits_R_rejects",0)
    assert predicates["F_rejects_after_R"]==report["counts"].get("R_admits_F_rejects",0)
    payload=dict(tag=tag,maps=len(cases_seen),counts=dict(combined),types=dict(labels),history=dict(hist_cert),
                 filter_effect=dict(predicates),input_sha256=sha(file))
    with (HERE/(tag+"-audit.json")).open("x",encoding="utf-8") as out:
        json.dump(payload,out,indent=2)
    print(json.dumps(payload))
if __name__=="__main__":
    main(sys.argv[1])
