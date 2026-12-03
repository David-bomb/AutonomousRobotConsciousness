import json
from banks import HERE,RUN,sha,write
from controller import CONFIG

def main():
    r=json.loads((HERE/"pick/summary.json").read_bytes());model=json.loads((HERE/"model.json").read_bytes())
    def rank(k):
        x=r["modes"][k];p=r["pairs"]["wave9/"+k]
        return (-x["outcomes"].get("SUCCESS",0),len(p["losses"]),len(x["changes"]),list(CONFIG).index(k))
    groups={g:[k for k in CONFIG if k.startswith(g+"-")] for g in ("point","augmented","robust","local","critical")}
    for family,tag in (("point","state-native"),("augmented","state-aug"),("robust","state-robust")):
        groups[family].extend(k for k in CONFIG if k.startswith(tag+"-"))
    groups["combined"]=["agreement","neighbor-veto"]
    families={k:min(v,key=rank) for k,v in groups.items()}
    winner=min((v for k,v in families.items() if k!="point"),key=rank)
    write(HERE/"weights.json",dict(mode=winner,model=model))
    deps=("wave9/seal.json","wave9/first_combined.py","wave9/selection.json","transfer/first-choice/frozen.pt",
          "transfer/first-choice/first_policy.py","wave6/seal.json","wave6/final_entry.py","wave6/selection.json",
          "margins/arrival-margin/seal.json","margins/arrival-margin/arrival_policy.py","margins/arrival-margin/frozen.pt",
          "origin/arrival-arbitration/sources.py","origin/arrival-arbitration/features.py")
    assert sha(RUN/"wave9/seal.json")=="a9c29a3bdb3400cc32ac7267cbd421f6cb83b9dcf58ad8265f20d28a8f6053ca"
    deps_runtime=["weights.json","model.py","neural.py","core.py","controller.py","banks.py","feature-schema.json",
                  "banks.json","hold-1.jsonl","hold-2.jsonl"]
    write(HERE/"freeze.json",dict(winner=winner,families=families,pick={k:rank(k) for k in CONFIG},
        files={p:sha(HERE/p) for p in deps_runtime},parents={p:sha(RUN/p) for p in deps},
        physical="One unmodified initial stock, first-max action; after first act always original wave9.",
        selection="Best trained with neighbors by physical pick finishes, fewest lost wave9 finishes, fewer changed first actions, predetermined order. Point native-only chosen separately."))
    print(winner,families,flush=True)
if __name__=="__main__":main()
