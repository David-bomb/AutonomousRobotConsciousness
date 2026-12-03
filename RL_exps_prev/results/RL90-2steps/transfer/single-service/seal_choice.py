"""Select and seal using only the named complete training comparisons."""
import json
from types import SimpleNamespace
from shared import HERE
from freeze import main as freeze

def scores(file,name):
    table=json.loads((HERE/file).read_bytes())
    s=table["configs"][name]
    return dict(n=table["maps"],net=s["gain"]-s["loss"],gain=s["gain"],loss=s["loss"],edited=s["edited_maps"])

def main():
    pick="pick-finalists.summary.json";logs=["seq-risk.summary.json","seq-finalists.summary.json"]
    ranking=[]
    for name,path in (("risk-tight.json",logs[0]),("proof-guard.json",logs[0]),("combined-sparse-simple.json",logs[1])):
        p=scores(pick,name);s=scores(path,name)
        assert p["n"]==100 and s["n"]==200
        # Reject a net regression before comparing the summed net gains and intervention count.
        key=[int(min(p["net"],s["net"])>=0),s["net"]+p["net"],-s["loss"]-p["loss"],-s["edited"]-p["edited"]]
        ranking.append(dict(candidate=name,pick=p,sequence=s,order=key))
    ranking.sort(key=lambda r:tuple(r["order"]),reverse=True)
    (HERE/"selection.json").write_text(json.dumps(ranking,indent=2))
    z=ranking[0];p=z["pick"];s=z["sequence"]
    reason=(f"Парное изменение учебных финишей на pick {p['gain']} спасено, {p['loss']} потеряно. "
            f"На первой серии sequence/train {s['gain']} спасено, {s['loss']} потеряно. "
            "Применён зарегистрированный порядок по чистому эффекту и числу вмешательств")
    files=["selection_rule.json","selection.json",pick,*logs,"station-goal.summary.json","station-options.summary.json","warm-fuel.summary.json"]
    freeze(SimpleNamespace(candidate=z["candidate"],reason=reason,inputs=files))

if __name__=="__main__":main()
