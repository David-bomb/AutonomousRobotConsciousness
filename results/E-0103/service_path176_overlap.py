"""Пересечение найденных решений с прежними одиночными изменениями сети 176."""
from collections import Counter
from pathlib import Path
import torch

from service_path176 import checked,OUT,ACTOR,TAG
from service_post176 import verified,OUT as OLD
from service_post48 import mask
from protocol import HERE,digest,course


def amounts(samples):
    counter=Counter()
    for row in samples:
        single=row["n"]==1
        known=row["old_parent"]
        counter.update(parents=1,single=int(single),known=int(known),new=int(not known),
            known_same_action=int(row["old_action_wins"]),unmeasured=int(not row["measured"]),
            known_failed=int(row["measured"] and not row["old_action_wins"]),
            multiple_old_success=int(not single and known),one_new=int(single and not known),
            two_new=int(row["n"]==2 and not known),long_new=int(row["n"]>2 and not known))
    return counter


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    records,features=checked()
    z,(_,_,reward),_=verified(TAG)
    old=reward>0
    known=torch.from_numpy(mask({k:v.numpy()for k,v in z.items()}))
    results=[]
    for rec in records:
        i=rec["index"]
        item=rec["selected"]
        step=item["mismatch"][0]
        action=int(item["commands"][step])
        before=torch.where(z["index"]==i)[0]
        tape=torch.where(features["index"]==i)[0]
        assert len(before)>step and len(tape)>step
        assert torch.allclose(z["head"][before[:step+1]],features["head"][tape[:step+1]],atol=2.e-5,rtol=0.)
        j=before[step]
        assert int(z["action"][j])!=action and not z["won"][j]
        assert torch.equal(z["action"][before[:step]],features["action"][tape[:step]])
        measured=bool(known[j,action])
        won=bool(old[j,action])
        old_any=bool(old[before].any())
        assert not won or measured
        assert bool(old[before[0]].any())==rec["native_first_ok"]
        if len(item["mismatch"])==1 and measured:
            assert won and abs(float(reward[j,action])-item["reward"])<1.e-6
        results.append(dict(index=i,n=len(item["mismatch"]),fit=rec["fit"],later=not rec["native_first_ok"],
            step=step,action=action,old_parent=old_any,old_action_wins=won,measured=measured))
    stats={key:amounts([r for r in results if f(r)])for key,f in (
        ("all",lambda r:True),("elsewhere",lambda r:r["later"]),("fit_elsewhere",lambda r:r["later"]and r["fit"]),
        ("one_later",lambda r:r["later"] and r["n"]==1),("two",lambda r:r["n"]==2),
        ("long",lambda r:r["n"]>2))}
    course.register(OUT/"overlap.json",dict(code=digest(Path(__file__)),actor=digest(ACTOR/"weights.pt"),
        source=digest(OUT/"result.json"),first=digest(OLD/TAG/"result.json"),mask=digest(HERE/"service_post48.py"),
        stats=stats,records=results))
    print("Overlap",*(str((k,dict(stats[k]))) for k in ("elsewhere","fit_elsewhere","one_later","two")))


if __name__=="__main__":
    main()
