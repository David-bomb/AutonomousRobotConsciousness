"""После выбора по dev сопоставить 45 и прямой 44 с теми же обновлениями на двух seed."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
from service_wall45 import BASE,LEADER,OUT as PROFILE
import service_window_training as base
from service_window_training import ONLINE,TARGET,state
from frontier_data import FOLDER
from verify_series import evaluate

OUT=HERE/"wall45-transfer"
SOURCES={"control":BASE,"first":LEADER}
ARMS={"wall":[553+7*i for i in range(9) if i!=4],"service":list(base.COLUMNS),"start":[623,626]}
SEEDS=(SEED+5,SEED+6)

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seeds=SEEDS,weights={k:digest(f/"weights.pt") for k,f in SOURCES.items()},
        columns=ARMS,source=digest(PROFILE/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_wall45.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Separate dev-selected checkpoint 45 after phase 96 wall preparation, paired with its unmodified parent 44. Verify that only 8 wall columns changed. On both parents, compare continuing to update those versus updating only F/R symbols or absent-move flags. Pair every result over two additional seed values through 4096. Standard single Navigator throughout. Stop on independently verified online dev>=50.")
    course.register(OUT/"registration.json",spec)

def check():
    torch.set_num_threads(1)
    stages={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":set(stages)}
    for k,f in SOURCES.items():
        s=read(f/"summary.json")
        assert s["dev"]==(44 if k=="control" else 45)
        assert evaluate(f,s,ids,stages)==digest(f/"weights.pt")==read(f/"dev-native-cpu-replay.json")["weights"]
    with patch.object(base,"COLUMNS",ARMS["wall"]):
        changed=base.diff(state(BASE),state(LEADER))
        assert 0<changed<=1024
    assert len(set(sum(ARMS.values(),[])))==28
    assert read(PROFILE/"registration.json")["actor"]==digest(LEADER/"weights.pt")
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),changed=changed,all_verified=True,
        tests=[digest(HERE/p/"check.json") for p in ("margin44-training","window-training","start44-training")]))
    print(read(OUT/"check.json"),flush=True)

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"head44-training/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    results=[]
    for b in ONLINE:
        for seed in SEEDS:
            for arm,columns in ARMS.items():
                for key,donor in SOURCES.items():
                    tag=f"wall45-{arm}-{key}"
                    with patch.object(base,"COLUMNS",columns),patch.object(base,"PARENT",donor),patch.object(base,"OUT",OUT):
                        p=base.online(tag,dict(step=0,weights=digest(donor/"weights.pt")),b,seed)
                    results.append(dict(parent=key,columns=arm,**p))
                    if TARGET.exists():return
    course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
