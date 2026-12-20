"""Сверка зафиксированных альтернатив при точном совпадении карты и префикса."""
from pathlib import Path
import sys
import numpy as np
import torch

from protocol import HERE, course, digest, read
from frontier_data import FOLDER
from service_post48 import mask
import service_postcredit48_v2 as prior
import service_post49 as phase170
import service_postrecall49 as phase173
import service_post176 as phase176

ACTORS = {"minus50":phase170, "minus100":phase170, "separate":phase173, "eachnativefull":phase176}
OUT = HERE / "service-followup"


def unpack(data):
    z,(actions,starts,r),_ = data
    valid = mask({k:z[k].numpy() for k in ("q","action","step")})
    first = np.flatnonzero(z["step"].numpy()==0)
    assert len(first)==960 and np.array_equal(z["index"].numpy()[first],np.arange(960))
    assert np.array_equal(first[z["index"].numpy()],starts.numpy())
    final = np.r_[first[1:]-1,len(actions)-1]
    result = r.numpy()[final,actions.numpy()[final]]
    assert np.array_equal(z["won"].numpy().astype(bool),result[z["index"].numpy()]>0)
    assert np.all(valid[first].sum(axis=1)==7)
    return z["head"],actions.numpy(),valid,r.numpy(),np.r_[first,len(actions)],result


def common_rows(old, now):
    # With the same task and prefix the observation preceding the first different action is still shared.
    x,a,_,_,l,_ = old
    y,b,_,_,r,_ = now
    common = np.zeros(960,dtype=np.int64)
    maxerr = 0.
    for i in range(960):
        n = min(l[i+1]-l[i],r[i+1]-r[i])
        differences = np.flatnonzero(a[l[i]:l[i]+n] != b[r[i]:r[i]+n])
        take = int(differences[0]+1) if len(differences) else n
        if not len(differences):
            assert l[i+1]-l[i] == r[i+1]-r[i]
        common[i] = take
        maxerr = max(maxerr,float((x[l[i]:l[i]+take]-y[r[i]:r[i]+take]).abs().max()))
    assert maxerr <= 2.e-5 and (common>0).all()
    return common,maxerr


def compare(src, dst, common):
    _,a,ok,r,l,base = src
    _,b,avail,s,j,new = dst
    idx,act = np.nonzero(ok)
    task = np.searchsorted(l[1:],idx,side="right")
    step = idx-l[task]
    shared = step<common[task]
    obs = j[task]+np.where(shared,step,0)
    greedy = (act==b[obs]) & shared
    known = greedy | (avail[obs,act] & shared)
    assert np.all(known[step==0]) and not (greedy & avail[obs,act]).any()
    primary = r[idx,act].astype(np.float64)
    other = np.where(greedy,new[task],s[obs,act]).astype(np.float64)
    success = primary>0
    hit = (other>0) & known
    losses = base[task]==0
    both = losses & (new[task]==0)
    def summary(use):
        joint = use & known
        assert np.isfinite(other[joint]).all()
        data = dict(n=int(use.sum()),maps=len(set(task[use])), shared=int((shared&use).sum()),
            missing_prefix=int((~shared&use).sum()), unavailable=int((shared&~known&use).sum()),
            observed=int(joint.sum()), chosen=int((greedy&use).sum()), alternative=int((joint&~greedy).sum()),
            win_win=int((success&hit&use).sum()), win_fail=int((success&~hit&joint).sum()),
            fail_win=int((~success&hit&use).sum()), fail_fail=int((~success&~hit&joint).sum()),
            same_return=int(((primary==other)&joint).sum()), observed_maps=len(set(task[joint])),
            successful_maps=len(set(task[hit&use])), retained_maps=len(set(task[success&hit&use])))
        assert data["n"] == data["missing_prefix"] + data["unavailable"] + data["observed"]
        assert data["observed"] == data["chosen"]+data["alternative"] == sum(data[k] for k in ("win_win","win_fail","fail_win","fail_fail"))
        return data
    groups = {"all": np.ones(len(idx),bool), "all_first":step==0, "alternatives_on_both":known&~greedy,
              "rescues":success&losses, "both_failed":both, "both_failed_rescues":success&both,
              "both_failed_first":success&both&(step==0), "both_failed_later":success&both&(step!=0)}
    return {k:summary(v) for k,v in groups.items()}


def main(tags):
    torch.set_num_threads(1)
    old = unpack(prior.data_of(0))
    for tag in tags:
        actor = ACTORS[tag]
        new = unpack(actor.verified(tag))
        sizes,err = common_rows(old,new)
        fwd = compare(old,new,sizes)
        rev = compare(new,old,sizes)
        l = fwd["alternatives_on_both"]
        r = rev["alternatives_on_both"]
        assert l["n"]==r["n"] and l["win_win"]==r["win_win"] and l["win_fail"]==r["fail_win"] and l["fail_win"]==r["win_fail"]
        for folder,statistics in [(prior.BANK/"0",fwd), (actor.OUT/tag,rev)]:
            counts = read(folder/"result.json")["counts"]
            assert statistics["all"]["n"]==counts["alternatives"]
            assert statistics["rescues"]["n"]==counts["rescue_win"]
            assert statistics["rescues"]["maps"]==counts["rescue_parents"]
        output = OUT / f"prefix-{tag}.json"
        course.register(output,dict(code=digest(Path(__file__)),train=digest(FOLDER/"train.json"),
            baseline=digest(prior.BANK/"0"/"result.json"),actor=digest(actor.OUT/tag/"result.json"),
            tag=tag,shared_states=int(sizes.sum()),max_feature_error=err,forward=fwd,reverse=rev,
            scope="960 native train tasks. Original observation shared through the first different command. "
                  "Use recorded greedy return when the other actor chooses that very command. "
                  "Omit missing measurement or divergent prefix from success and failure counts."))
        print(tag,int(sizes.sum()),err)
        for part in ("all","rescues","both_failed_rescues","both_failed_first","both_failed_later"):
            v=fwd[part]
            print(part,*(v[k]for k in ("n","observed","chosen","win_win","win_fail","fail_win","observed_maps","retained_maps")))


if __name__=="__main__":
    assert sys.argv[1:] and all(k in ACTORS for k in sys.argv[1:])
    main(sys.argv[1:])
