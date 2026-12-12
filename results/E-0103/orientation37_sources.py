"""Найти агента с дополняющими реальными исходами на учебных картах нового снимка 37."""
from collections import defaultdict,Counter
from pathlib import Path
import torch
from frontier_data import FOLDER
from orientation37_transfer import PARENT
from policy_impl import Navigator
from protocol import HERE,SEED,course,digest,read
from retry_candidates import rides
from service_specialists import OUT as BANK

OUT=HERE/"orientation37-sources"
KEYS=("leader34","candidate1","candidate2")


def main():
    torch.set_num_threads(1)
    prior=read(BANK/"registration.json")["actors"]
    spec=dict(driver=digest(Path(__file__)),weights=digest(PARENT/"weights.pt"),source=digest(PARENT/"dev-native-cpu-replay.json"),
              controls={k:prior[k] for k in KEYS},train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
              design="Re-drive the preparatory 37 single-view actor once on each of the 960 original train and 40 held "
              "parents. Compare with complete existing native tapes of online34, broad33 and service32. Nominate a potential "
              "second collector only on the train960 map outcomes, by largest lesser count of mutually exclusive wins, "
              "then pooled coverage and donor label. Require at least 20 complementary wins on EACH side and at least "
              "four represented families on BOTH sides. No route splicing or model switch at native evaluation; a passing "
              "gate permits measuring real disagreement suffixes in supplementary training only.")
    course.register(OUT/"registration.json",spec)
    net=Navigator().eval()
    net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cpu",weights_only=True)["state"])
    out={}
    files={}
    refs={}
    for split,rows in (("train",read(FOLDER/"train.json")["native"]),("held",read(FOLDER/"probe.json")["native"])):
        stats=defaultdict(lambda:defaultdict(Counter))
        files[split]={}
        refs[split]={k:{} for k in KEYS}
        for i in range(0,len(rows),20):
            if (HERE/"verified-target.json").exists(): return
            group=rows[i:i+20]
            f=OUT/split/f"{i:04d}.json"
            if not f.exists(): course.register(f,rides(net,group,0.,SEED))
            own=read(f)
            files[split][f.name]=digest(f)
            assert [r["name"] for r in group]==[r["name"] for r in own]
            for k in KEYS:
                used=BANK/k/split/f.name
                rs=read(used)
                refs[split][k][f.name]=digest(used)
                for row,a,b in zip(group,own,rs,strict=True):
                    assert row["name"]==a["name"]==b["name"]
                    x,y=a["success"],b["success"]
                    for kind in ("all",row["family"]):
                        stats[k][kind].update(n=1,own=x,other=y,union=x or y,both=x and y,only_own=x and not y,only_other=y and not x)
        out[split]=stats
    valid=[]
    for k,data in out["train"].items():
        s=data["all"]
        counts=[sum(v[label]>0 for f,v in data.items() if f!="all") for label in ("only_own","only_other")]
        minimum=min(s["only_own"],s["only_other"])
        if minimum>=20 and min(counts)>=4: valid.append((minimum,s["union"],k))
    selected=max(valid)[2] if valid else None
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),comparisons=out,
                    for37=files,other_refs=refs,nominee=selected))
    print("New source37, native complementary maps",{k:dict(v["all"]) for k,v in out["train"].items()},
          "held",{k:dict(v["all"]) for k,v in out["held"].items()},"eligible",selected,flush=True)


if __name__=="__main__": main()
