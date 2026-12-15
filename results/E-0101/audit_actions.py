"""После закрытия серии сверить замороженную сеть с командами записанного зачёта."""
from course import (HERE,CourseRide,assess_rows,digest,enriched,learning,read,save,torch,trainer)


@torch.no_grad()
def main():
    terminal=read(HERE/"series-result.json")
    assert terminal["reason"] in ("threshold","registered runs finished; verify coverage and diagnose remaining variants")
    rows=[enriched(r) for r in assess_rows("official")]
    audit={}
    for folder in sorted((HERE/"official").iterdir()):
        decision=read(folder/"decision.json")
        candidate=read(folder/"nomination.json")["nominee"]
        weights=HERE/candidate["weights"]
        assert digest(weights)==decision["weights"]==candidate["sha256"]
        net=learning.Learner(dict(method="sarsa",batch=48,lr=.0001,epsilon=[0.,0.])).net
        net.load_state_dict(torch.load(weights,weights_only=True,map_location="cuda")["state"])
        net.eval()
        verified=0
        for start in range(0,100,16):
            active=[]
            for i in range(start,min(100,start+16)):
                record=read(folder/"rides"/f"{i:03}.json")
                assert record["name"]==rows[i]["name"]
                active.append((CourseRide(rows[i]),record))
            cache={}
            while active:
                views=[r.view() for r,_ in active]
                fresh=list(dict.fromkeys(v for v in views if v not in cache))
                if fresh:
                    values=net(*trainer.tensors([trainer.encode(v) for v in fresh]))
                    cache.update(zip(fresh,values.argmax(1).tolist()))
                ongoing=[]
                for (ride,record),view in zip(active,views):
                    command=int(record["commands"][ride.env.steps])
                    assert cache[view]==command
                    done=ride.step(command)[1]
                    verified+=1
                    if done:
                        assert ride.env.steps==len(record["commands"])
                        assert ride.env.status.name==record["status"]
                    else:
                        ongoing.append((ride,record))
                active=ongoing
        audit[folder.name]=dict(maps=100,matched_commands=verified,weights=decision["weights"])
    save(HERE/"inference-audit.json",audit)
    print(audit)


if __name__=="__main__":
    main()
