"""PH08 fits the registered rank architecture without the six count channels."""
import json
import time
import traceback
from run import DATA,HERE,append,bank,entries,evaluate,load,np,obj,save,sha,torch,weights
from train import datasets,diagnose
from summarize import pair


def main():
    assert (DATA/"PH04-complete.json").exists()
    with (DATA/"PH08-started.json").open("x",encoding="utf-8") as file:
        json.dump(dict(start=time.time(),protocol=sha(HERE/"protocol-control.md"),source=sha(HERE/"geometry_control.py")),file)
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        prop=torch.cuda.get_device_properties(0)
        torch.cuda.set_per_process_memory_fraction(min(1.,.45*1024**3/prop.total_memory))
        torch.manual_seed(40002)
        rng=np.random.default_rng(40002)
        fit=list(datasets("fit").values())
        x=np.concatenate([b[0] for b in fit])
        y=np.concatenate([b[1] for b in fit])
        net=load("before.pt","cuda")
        opt=torch.optim.AdamW(net.rank.parameters(),lr=.001,weight_decay=.0001)
        for epoch in range(1,9):
            order=rng.permutation(len(x))
            total=0.; den=0
            for i in range(0,len(order),128):
                ids=order[i:i+128]
                feat=torch.from_numpy(x[ids]).to("cuda")
                correct=torch.from_numpy(y[ids]).to("cuda")
                scores=net.ranking(feat,ablate=True)
                num=correct.sum(-1)
                valid=num>0
                loss=(-(scores.log_softmax(-1)*correct).sum(-1)/num.clamp_min(1))[valid].mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.rank.parameters(),1.)
                opt.step()
                count=int(valid.sum())
                den+=count; total+=count*loss.item()
            append("PH08-learning.jsonl",dict(epoch=epoch,queries=den,ce=total/den,peak_bytes=torch.cuda.max_memory_allocated()))
            weights(net,"PH08-latest.pt")
        net.gain.fill_(obj("PH02-selected.json")["gain"])
        weights(net,"geometry-only.pt")
        diagnose(load("geometry-only.pt"),"PH08",ablate=True)
        evaluate(bank("dev"),"geometry-only.pt","PH08",ablate=True)
        names=lambda file:{r["name"]:r for r in entries(DATA/file)}
        outcome=pair(names("PH08-dev.jsonl"),names(obj("PH02-selected.json")["tag"]+"-dev.jsonl"))
        matched={}
        for k in ("T00","T01"):
            with np.load(DATA/f"PH08-{k}-predictions.npz") as geo,np.load(DATA/f"PH02-{k}-predictions.npz") as full:
                mask=geo["valid"]&geo["excess"]
                assert np.array_equal(mask,full["valid"]&full["excess"])
                b,a=geo["correct"][mask],full["correct"][mask]
                matched[k]=dict(n=len(a),geometry=int(b.sum()),paths=int(a.sum()),gain=int((a&~b).sum()),
                                loss=int((~a&b).sum()))
        save("PH08-comparison.json",dict(dev=outcome,excess=matched,weights=sha(DATA/"geometry-only.pt")))
        save("PH08-complete.json",dict(end=time.time()))
    except BaseException:
        save("PH08-failed.json",dict(traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
