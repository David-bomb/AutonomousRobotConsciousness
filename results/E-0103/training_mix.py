"""Сколько сигнала в смешанном курсе давали исходные полные лабиринты."""
from collections import Counter
import json
from family_report import HERE, read, sha

def main():
    pools=read(HERE/"train-pools.json")
    rows=[r for pool in pools.values() for r in pool]
    families={r["family"] for r in pools["6"]}
    original={r["task_id"] for r in rows if r["family"] in families and not r.get("parent")}
    labyrinth={r["task_id"] for r in rows if r["family"] in families}
    result={}
    for key in ("grpo-g16-grpo","grpo-g32-grpo","llds-g32-grpo"):
        folder=HERE/"runs"/(key+"-s95002")
        for budget in ((65536,) if key=="grpo-g16-grpo" else (65536,262144)):
            snapshot=folder/str(budget)/"summary.json"
            cap=read(snapshot)["commands"]
            stats={k:Counter() for k in ("native","local_maze","stages1_5")}
            seen={k:set() for k in stats}
            prev=updates=0
            with (folder/"groups.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    g=json.loads(line)
                    k="native" if g["task"] in original else "local_maze" if g["task"] in labyrinth else "stages1_5"
                    seen[k].add(g["task"])
                    c=stats[k]
                    n=len(g["rides"])
                    c["groups"]+=1
                    c["rides"]+=n
                    c["wins"]+=g["wins"]
                    c["mixed"]+=0<g["wins"]<n
                    c["nonconstant"]+=g["varying"]
                    c["zero_finish"]+=g["wins"]==0
                    c["commands"]+=g["commands"]-prev
                    c["updates"]+=g["updates"]-updates
                    if g["varying"]:
                        c["updates_in_varied"]+=g["updates"]-updates
                    prev,updates=g["commands"],g["updates"]
                    if prev==cap:
                        break
            assert sum(c["commands"] for c in stats.values())==cap
            for k,c in stats.items():
                c["unique_tasks"]=len(seen[k])
            result[key+"/"+str(budget)]=stats
    data=dict(train_bank=sha(HERE/"train-pools.json"),native_tasks=len(original),rows=result)
    path=HERE/"training-mix.json"
    serialized=json.dumps(data,indent=2)
    if path.exists():
        assert read(path)==data
    else:
        path.write_text(serialized,encoding="utf-8")
    for k,v in result.items():
        print(k,[(n,c["groups"],c["wins"],c["mixed"],c["zero_finish"]) for n,c in v.items()])

if __name__=="__main__":
    main()
