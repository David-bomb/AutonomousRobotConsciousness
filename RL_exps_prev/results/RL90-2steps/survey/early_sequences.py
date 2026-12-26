"""Measure the duration of an early teacher intervention using every failed train case."""
import argparse
import json
import torch
from late_sequences import HERE,SOURCE,env_for,prefix,teacher,clone,branch


def measure(i,row,case):
    seq=bytes.fromhex(case["base"]["actions"])
    t=case["first_irreversible"]
    late=json.loads((HERE/"late-sequence-data"/f"{i:05}.json").read_bytes())
    assert late["step"]==t and late["geometry"]==row["geometry"]
    if late["late"]:return None
    env,pair=prefix(env_for(row),seq,t)
    oracle=teacher.Teacher(env.level)
    assert oracle.scores(env)[seq[t]]>=teacher.INF and min(oracle.scores(env))<teacher.INF
    modes=(1,3,8,24,"station","finish")
    result={str(n):branch(clone(env),pair,oracle,n) for n in modes}
    assert result["finish"]["outcome"]=="SUCCESS"
    return dict(index=i,geometry=row["geometry"],prefix=seq[:t].hex(),stage=late["stage"],runs=result)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("begin",type=int);p.add_argument("end",type=int)
    a=p.parse_args();assert 0<=a.begin<a.end<=600
    torch.set_num_threads(1)
    out=HERE/"early-sequence-data";out.mkdir(exist_ok=True)
    rows=SOURCE.read_bytes().splitlines()
    for i in range(a.begin,a.end):
        dst=out/f"{i:05}.json"
        if dst.exists():continue
        case=json.loads((HERE/"late-opportunity-data"/dst.name).read_bytes())
        if case["first_irreversible"] is None:continue
        record=measure(i,json.loads(rows[i]),case)
        if record is not None:
            tmp=dst.with_suffix(".partial");tmp.write_text(json.dumps(record,separators=(",",":")),encoding="utf8")
            tmp.replace(dst)
