"""Сравнить точность учебного решения с исходом всей поездки после 128, 512 и 2048 обновлений."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import paired_orientation_student as student
from policy_impl import Navigator
from protocol import HERE,course,digest,read

OUT=HERE/"orientation-learning-curve"


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    roots={f"{kind}-{b}":folder/"models/warm"/str(b) for b in student.STEPS
           for kind,folder in (("native",student.paired.OUT/"hard"),("oriented",student.OUT))}
    spec=dict(code=digest(Path(__file__)),protocol=digest(student.OUT/"registration.json"),check=digest(student.OUT/"check.json"),
              models={k:digest(f/"weights.pt") for k,f in roots.items()},
              design="For both preparations at identical effective budgets, score all physical orientations of all 221 "
              "certified training decisions. Separate old/new winning teachers and equal-weight parents. Compare whole native "
              "greedy dev (already frozen), independently held native40 and confusion against the actual successful action. "
              "These are in-sample decision targets for the augmented arm, so do not equate decision accuracy with navigation generalization.")
    course.register(OUT/"registration.json",spec)
    data,_,options,_base=student.load()
    _,where=options
    active=np.nonzero(where>=0)[0]
    all_tags=[]
    for m in read(student.paired.OUT/"data.json")["shards"]:
        all_tags.extend((m["task"],t) for t in read(student.paired.OUT/"shards"/(m["task"]+".json"))["tags"])
    info=[all_tags[i] for i in active]
    ix=(where[active,None]+np.arange(8)).reshape(-1)
    label=data["action"][ix]
    assert len(label)==221*8 and all(t["kind"]=="decision" for _,t in info)
    result={}
    for k,root in roots.items():
        net=Navigator().eval()
        net.load_state_dict(torch.load(root/"weights.pt",map_location="cpu",weights_only=True)["state"])
        hit=[]
        for i in range(0,len(ix),32):
            batch=ix[i:i+32]
            logits=net(torch.as_tensor(data["grids"][batch],dtype=torch.uint8),torch.as_tensor(data["geometry"][batch],dtype=torch.long),
                       torch.as_tensor(data["local"][batch],dtype=torch.float32))
            hit.extend(logits.argmax(1).numpy()==label[i:i+len(batch)])
        hits=np.asarray(hit).reshape(-1,8)
        by=defaultdict(lambda:defaultdict(list))
        for (t,tag),line in zip(info,hits,strict=True):
            by[tag["winner"]][t].append(line)
        d=read(root/"summary.json")
        res=dict(dev=d["dev"],held=d["probe"]["native"]["wins"],stage=d["stage"])
        for tag,parents in by.items():
            rate=np.mean([np.mean(lines,axis=0) for lines in parents.values()],axis=0)
            res[tag]=dict(parents=len(parents),original=float(rate[0]),other_seven=float(rate[1:].mean()),all=float(rate.mean()))
        result[k]=res
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),outcomes=result))
    print("Matched decision learning curves",{k:(v["dev"],v["held"],round(v["old"]["original"],3),round(v["old"]["other_seven"],3)) for k,v in result.items()},flush=True)


if __name__=="__main__": main()
