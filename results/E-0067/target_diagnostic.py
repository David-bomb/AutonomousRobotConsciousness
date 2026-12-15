from collections import Counter, defaultdict
from scipy.sparse.csgraph import dijkstra
from common import *


if __name__=="__main__":
    out=output("W-ERR")
    labels=ROOT/"results/E-0041/runs/Y01L/labels.jsonl"
    if sha(labels)!="87501d22495b31f995a2e8dff2998bbe3e97a529563d865786826dffe44b8b69":
        raise ValueError("unapproved witness labels")
    bank=read(admitted(BANK));archive={r["name"]:r for r in read(labels)}
    held=set(sum(split()["held"],[]));source=RUN/"W01t/observations.jsonl"
    weights=RUN/"W02t/frozen.pt"
    if sha(weights)!=json.loads((weights.parent/"result.json").read_text())["sha"]:raise ValueError("weights changed")
    write(out/"dependencies.json",dict(labels=sha(labels),observations=sha(source),weights=sha(weights),split=sha(RUN/"W-LOCK/split.json")))
    obs=defaultdict(list)
    for r in read(source):
        if r["i"] in held:obs[r["i"]].append(r)
    assert set(obs)==held
    torch.set_num_threads(1);m=initial();m.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    totals=defaultdict(Counter);coverage=defaultdict(set)
    for i,rows in obs.items():
        row=bank[i];record=archive[row["name"]];path=record["path"];w=len(row["grid"][0])
        sites=record["sites"]+[path[-1]];visits=[];t=0
        for site in sites:
            t=path.index(site,t+1);visits.append(t)
        grid=np.array([list(r) for r in row["grid"]])!="#"
        graph_=graph(grid);fields={}
        for r in rows:
            t=r["t"];x,y=path[t];pos=y*w+x
            z=next(site for site,tick in zip(sites,visits) if tick>t)
            witness=z[1]*w+z[0];target=r["target"]
            key=("baffles" if row["family"]=="baffles" else "other")+("/active" if r["available"] else "/inactive")
            coverage[key].add(i);c=totals[key];c["observations"]+=1
            if target==pos:
                c["at_target"]+=1
                append(out/"cases.jsonl",dict(i=i,t=t,category=key,target=target,witness=witness,at_target=True));continue
            for site in (target,witness):
                if site not in fields:fields[site]=dijkstra(graph_,indices=site,unweighted=True)
            legal=np.asarray(r["base"])>-999
            ends=pos+OFFSETS[legal,0]+w*OFFSETS[legal,1]
            masks=[]
            for site in (target,witness):
                mask=np.zeros(8,bool);field=fields[site]
                mask[legal]=field[ends]==field[pos]-1
                if not mask.any():raise ValueError((row["name"],t,site))
                masks.append(mask)
            base=np.array(r["base"],np.float32);b=int(base.argmax());a=b
            if r["available"]:
                with torch.no_grad():a=int(m(torch.tensor(r["x"]),torch.from_numpy(base))[0].argmax())
            measures=dict(count=1,same_address=int(witness==target),overlap=int((masks[0]&masks[1]).any()),
                          base_own=int(masks[0][b]),base_witness=int(masks[1][b]),
                          trained_own=int(masks[0][a]),trained_witness=int(masks[1][a]))
            c.update(measures)
            append(out/"cases.jsonl",dict(i=i,t=t,category=key,target=target,witness=witness,
                                         masks=[x.tolist() for x in masks],baseline=b,prepared=a,**measures))
    write(out/"result.json",{key:dict(maps=len(coverage[key]),**c) for key,c in totals.items()})
