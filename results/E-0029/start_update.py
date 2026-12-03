"""O10m. На стартовых наблюдениях T00 проверяет смену детерминированных команд."""
import json
from run_start import DATA,HERE,BlindView,Environment,Policy,bank,entries,load,np,save,sha,torch


def main():
    torch.set_num_threads(1)
    assert (DATA/"O10-complete.json").exists()
    with (DATA/"O10m-started.json").open("x",encoding="utf-8") as f:
        json.dump({"source":sha(HERE/"start_update.py")},f)
    updates=entries(DATA/"O10-updates.jsonl")
    models=[load(p) for p in ("start-before.pt","start-sup.pt","start-frozen.pt")]
    states=[m.outcome.state_dict() for m in models]
    same=all(torch.equal(v,states[k][name]) for k in (1,2) for name,v in states[0].items())
    assert same
    metadata=dict(frozen_tensors=len(states[0]),frozen_exact_all_stages=same,
                  original_dispute_head=sha(DATA/"outcome-sup.pt"))
    first=next((u for u in updates if u["norm"]>0),None)
    if first is None:
        save("O10m-summary.json",dict(nonzero_updates=0,**metadata))
        return
    step=first["update"]
    before=Policy(load(f"O10-live-{step:02}.pt"))
    after=load(f"O10-u{step:02}.pt")
    names=json.loads((DATA/"O08d-split.json").read_text())["rl"]
    cases=bank("train")
    all_changes=[]
    max_dp=0.
    first_dp=0.
    disputes=batch_disputes=0
    for i,name in enumerate(names):
        fam,lvl=cases[name]
        v=BlindView.observe(Environment(lvl).view)
        orig,alt,x=before.proposer.proposal(v)
        if x is None:
            continue
        disputes+=1
        in_batch=i//32+1==step
        batch_disputes+=in_batch
        with torch.no_grad():
            outputs=[(net(torch.from_numpy(x))-net.threshold).item() for net in (before.net,after)]
        p=.2+.6/(1+np.exp(-np.asarray(outputs)/.25))
        delta=abs(float(p[0]-p[1]))
        max_dp=max(max_dp,delta)
        if in_batch:
            first_dp=max(first_dp,delta)
        if (outputs[0]>0)!=(outputs[1]>0):
            all_changes.append(dict(name=name,family=fam,in_first_batch=in_batch,original=orig,alternative=alt,
                   from_action=(alt if outputs[0]>0 else orig)[1],to_action=(alt if outputs[1]>0 else orig)[1],
                   old_margin=outputs[0],new_margin=outputs[1]))
    save("O10m-summary.json",dict(step=step,maps=len(names),disputes=disputes,batch_disputes=batch_disputes,
         first_batch_flips=sum(r["in_first_batch"] for r in all_changes),total_flips=len(all_changes),
         batch_max_probability_change=first_dp,all_max_probability_change=max_dp,changes=all_changes,**metadata))


if __name__=="__main__":
    main()
