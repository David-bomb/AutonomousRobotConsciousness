"""Audit fresh W4 with recomputed inherited weights; retain real divergences and per-map paired evidence."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import gzip
import zlib
import math
import struct
from io import BytesIO
from zipfile import ZipFile
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent
BASE="results/RL90-2steps/"
OWN=HERE/"retrained";NEW=HERE/"rebuilt"/BASE
def digest(data):return sha256(data).hexdigest()
def main():
    out={}
    sealed=json.loads((NEW/"wave4/seal.json").read_bytes())
    for n,h in sealed["files"].items():assert digest((NEW/"wave4"/n).read_bytes())==h,n
    with ZipFile(HERE/"backup/original-w4.zip") as z:
        def old(n):return z.read(BASE+n)
        differences={}
        for n,h in json.loads(old("wave4/seal.json"))["files"].items():
            if h!=sealed["files"][n]:differences[n]=[h,sealed["files"][n]]
        out["seal_differences"]=differences;out["seal_sha256"]=digest((NEW/"wave4/seal.json").read_bytes())
        select={}
        for name in ("direct-fit","proof-fit","surveys-fit","combination-fit","learned-fit","ensemble-fit","control-fit","selection-fit","selection-pick","control-pick","reported-dev","reported-A","reported-B"):
            fn="fuelreturn/"+name+".jsonl"
            a=(NEW/fn).read_bytes();b=old(fn);stats=Counter()
            for x,y in zip(map(json.loads,a.splitlines()),map(json.loads,b.splitlines()),strict=True):
                assert (x["name"],x["geometry"])==(y["name"],y["geometry"])
                for v,w in zip(x["results"],y["results"],strict=True):
                    stats.update(episodes=1,steps=v["steps"],same_actions=v["actions"]==w["actions"],same_terminal=v["outcome"]==w["outcome"])
            select[name]=dict(stats,new_sha256=digest(a),archive_sha256=digest(b))
        out["fit_and_pick"]=select
        out["winner"]={"original":json.loads(old("fuelreturn/weights.json")),"new":json.loads((NEW/"fuelreturn/weights.json").read_bytes()),
                      "weights_sha256":digest((NEW/"fuelreturn/weights.json").read_bytes())}
        pa=json.loads(old("wave4-decision.json"))
        out["promotion"]={"original":pa,"new":json.loads((NEW/"wave4-decision.json").read_bytes())}
        totals=defaultdict(Counter);episodes=[]
        for ref in json.loads(old("wave4-control/episodes.json")):
            split=ref["split"];name=ref["id"];k=split+"."+name
            r=json.loads((OWN/"evaluation"/(k+".json")).read_bytes())
            vectors=zlib.decompress((OWN/"score-vectors"/(k+".zlib")).read_bytes())
            assert digest(vectors)==r["scores_sha256"]
            assert len(vectors)==64*r["final"]["steps"]
            actions=bytes.fromhex(r["actions"]);same_scores=changed_scores=0;shared=0;first=None;old_actions=bytearray()
            with gzip.open(BytesIO(old("wave4-control/"+split+"/"+name+".jsonl.gz")),"rb") as stream:
                for line in stream:
                    s=json.loads(line)
                    if not isinstance(s,list):continue
                    a=s[10];j=len(old_actions);old_actions.append(a)
                    if first is not None or j>=len(actions):continue
                    q=struct.unpack_from("<8d",vectors,j*64);old_q=[-math.inf if x is None else x for x in s[9]]
                    assert max(range(8),key=q.__getitem__)==actions[j]
                    shared+=1;eq=sum(x==y for x,y in zip(q,old_q,strict=True))
                    same_scores+=eq;changed_scores+=8-eq
                    if a!=actions[j]:first=j+1
            assert digest(old_actions)==ref["actions_sha256"]
            new_ok=r["final"]["outcome"]=="SUCCESS";old_ok=ref["final"]["outcome"]=="SUCCESS"
            totals[split].update(episodes=1,old_success=old_ok,new_success=new_ok,rescued=new_ok and not old_ok,lost=old_ok and not new_ok,
                                exact_actions=actions==old_actions,exact_final=r["final"]==ref["final"],new_steps=r["final"]["steps"],
                                common_observations=shared,identical_scores=same_scores,different_scores=changed_scores)
            episodes.append(dict(name=name,split=split,geometry=r["geometry"],old_status=ref["final"]["outcome"],new_status=r["final"]["outcome"],
                                 old_steps=ref["final"]["steps"],new_steps=r["final"]["steps"],first_different_action=first,common_observations=shared,
                                 different_scores=changed_scores,archived_action_hash=ref["actions_sha256"],new_action_hash=digest(actions)))
        out["control"]={n:dict(v) for n,v in totals.items()};out["pairs"]=episodes
    (HERE/"retrained-comparison.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(out["control"])
if __name__=="__main__":main()

