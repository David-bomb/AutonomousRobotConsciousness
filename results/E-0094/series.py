"""Последовательный исполнитель зарегистрированных опытов E-0094."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIPLOM = HERE.parents[1]
JOURNAL = DIPLOM/"docs/experiments/journal.md"
EVAL = DIPLOM/"results/E-0020/evaluation"
RUNS = HERE/"runs"
REG = HERE/"registrations"
SIZES = (200,10,50,100,500,700,1000)
METHODS = ("q","sarsa","ppo","reinforce")
BUDGET = 262144
BASESEED = 9404
SECOND = 9405
VHASH = "a68db774fa4cc01b436c745358880e1a13b2a58a70645e20645dd6742c8e929b"
REG.mkdir(exist_ok=True)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value,file,indent=2,ensure_ascii=False)


def now():
    return datetime.now(timezone(timedelta(hours=3)))


def log(run, question, conditions, status, link):
    contents = JOURNAL.read_text(encoding="utf-8")
    lines = contents.splitlines()
    prefix = f"| {run} · "
    indices = [i for i,line in enumerate(lines) if line.startswith(prefix)]
    date = now().strftime("%d.%m") if not indices else lines[indices[0]].split(" · ")[1].split(" |")[0]
    row = f"| {run} · {date} | {question} | {conditions} | {status} | [Материалы]({link}) |"
    if indices:
        lines[indices[0]] = row
    else:
        pos = lines.index("## Итоги до 4 декабря")
        while not lines[pos-1].strip():
            pos -= 1
        lines.insert(pos,row)
    temp = JOURNAL.with_suffix(".e94.tmp")
    temp.write_text("\n".join(lines)+"\n", encoding="utf-8")
    os.replace(temp,JOURNAL)


def register(run, question, conditions, **spec):
    path = REG/(run+".json")
    if not path.exists():
        write(path,dict(run=run,date=now().isoformat(),question=question,conditions=conditions,**spec))
        log(run,question,conditions,"Зарегистрирован",f"../../results/E-0094/registrations/{run}.json")


def finish(run,status,link):
    record = read(REG/(run+".json"))
    log(run,record["question"],record["conditions"],status,link)


def command(args, stdout):
    with stdout.open("a",encoding="utf-8") as file:
        subprocess.run([sys.executable,*args],stdout=file,stderr=subprocess.STDOUT,check=True)


def key(run):
    result = read(RUNS/run/"result.json")
    score = next(c["dev"] for c in result["checkpoints"] if c["tag"]==result["selected"])
    return score["successes"],score["coverage"],-score["bump_rate"]


def publish_threshold(run, registration, reached):
    dest=HERE/"thresholds"/(run+".json")
    dest.parent.mkdir(exist_ok=True)
    decision=dict(registered_sha256=registration,threshold_reached=reached)
    if dest.exists():
        if read(dest)!=decision:
            raise ValueError("Threshold decision differs from the frozen registration")
        return
    temp=dest.with_suffix(".tmp")
    temp.write_text(json.dumps(decision),encoding="utf-8")
    temp.replace(dest)


def train(run,method,size,seed=BASESEED,reward="base",encoder="cnn",parent=None):
    original=run
    retry=0
    while (RUNS/run/"interrupted.json").is_file() and not (RUNS/run/"result.json").exists():
        finish(run,"Прерван, результат отсутствует",f"../../results/E-0094/runs/{run}/interrupted.json")
        previous=run
        retry+=1
        run=f"{original}-R{retry}"
    out = RUNS/run
    if not (REG/(run+".json")).exists() and out.exists() and run != "C94-200-Q":
        raise RuntimeError(f"Existing attempt without registration: {run}")
    question = "Сравнение с исходной сетью и вариантами на тех же картах" if not parent else f"Парное сравнение с {parent}"
    conditions = f"{method}, {size}, seed {seed}, {encoder}/{reward}"
    register(run,question,conditions,method=method,size=size,seed=seed,encoder=encoder,reward=reward,
             parent=parent,logical_run=original,retry_of=previous if retry else None,
             initialization="Navigator with manual seed",budget=BUDGET,
             checkpoints=[0,BUDGET//2,BUDGET],criteria=["dev finishes","coverage","negative bump rate"],
             source_sha={f:sha(HERE/f) for f in ("train.py","episodes.py","policy_impl.py")},
             splits_sha=sha(RUNS/"C94-BASE/subsets.json"))
    if not (out/"result.json").exists():
        if out.exists():
            raise RuntimeError(f"Unfinished attempt {run}. Check its live process before retry.")
        try:
            command(["-X","utf8","-B",str(HERE/"train.py"),"--run",run,"--method",method,
                     "--size",str(size),"--seed",str(seed),"--reward",reward,"--encoder",encoder,
                     "--budget",str(BUDGET)],REG/(run+".log"))
        except subprocess.CalledProcessError:
            finish(run,"Техническое прерывание",f"../../results/E-0094/registrations/{run}.log")
            raise
    r=read(out/"result.json")
    successes=key(run)[0]
    assert r["steps"]==BUDGET and r["output_bias_change"]>0
    finish(run,f"dev {r['initial_dev']['successes']} → {successes}/100, {r['updates']} обновлений",
           f"../../results/E-0094/runs/{run}/result.json")
    print(run,successes,"/100 dev",flush=True)
    return run


def validate(block, candidate):
    run = "C94-V-"+block.upper()
    cid = ("c94-"+block).lower()
    result = read(RUNS/candidate/"result.json")
    tag = result["selected"]
    source = RUNS/candidate/(tag+".pt")
    reg = EVAL/"frozen"/cid/"registered.json"
    register(run,f"Порог 86 для {candidate}",f"{tag}, validation-100",candidate=candidate,
             weights=sha(source),policy=sha(HERE/"policy_impl.py"),validation_sha=VHASH,decision="argmax")
    if not reg.exists():
        inbox = EVAL/"inbox"/cid
        inbox.mkdir(exist_ok=True)
        for src,dest in [(source,"frozen.pt"),(HERE/"policy_impl.py","policy_impl.py")]:
            shutil.copyfile(src,inbox/dest)
        manifest = EVAL.parent/"split/manifest.json"
        if read(manifest)["sha256"] != VHASH:
            raise ValueError("Validation manifest mismatch")
        spec = dict(weights="frozen.pt",files={f:sha(inbox/f) for f in ("frozen.pt","policy_impl.py")},
                    reviewer="E-0094 main_researcher",contract_review="C94-CHECK-R1. Один BlindView, CNN либо pooling, восемь логитов; исходник не читает внешних данных. Ресурсы и счётчик отсутствуют.",
                    decision_rule="CPU float32, argmax в порядке Move, новая память на карту",
                    journal_run=run,manifest_sha256=sha(manifest),validation_sha256=VHASH)
        if not (inbox/"freeze.json").exists():
            write(inbox/"freeze.json",spec)
        command(["-I","-B",str(EVAL/"evaluate.py"),"register",cid],REG/(run+".log"))
    spec=read(reg)["spec"]
    if (spec["files"]["frozen.pt"]!=sha(source) or spec["files"]["policy_impl.py"]!=sha(HERE/"policy_impl.py")
            or spec["validation_sha256"]!=VHASH or spec["journal_run"]!=run):
        raise ValueError("Frozen candidate differs from the E-0094 registration")
    public=subprocess.check_output([sys.executable,"-I","-B",str(EVAL/"c94_threshold.py"),cid,sha(reg),VHASH])
    reached=json.loads(public)
    if type(reached) is not bool:
        raise ValueError("Expected a binary threshold decision")
    publish_threshold(run,sha(reg),reached)
    finish(run,"Порог достигнут" if reached else "Порог не достигнут",f"../../results/E-0094/thresholds/{run}.json")
    return reached


def records(run, tag):
    return {r["name"]:r for r in (json.loads(l) for l in (RUNS/run/(tag+"-dev.jsonl")).read_bytes().splitlines())}


def signals(run):
    result=read(RUNS/run/"result.json")
    before=records(run,"initial")
    after=records(run,result["selected"])
    def early(rows):
        return sum(not r["success"] and r["length"]<=1 for r in rows.values())
    def cov(rows):
        return sum(r["coverage"] for r in rows.values())/len(rows)
    def count(rows):
        return sum(r["success"] for r in rows.values())
    sizes=sorted(r["h"]+r["w"] for r in before.values())
    large=sizes[3*len(sizes)//4]
    lost=[k for k in before if before[k]["success"] and not after[k]["success"] and
          before[k]["w"]+before[k]["h"]>=large and before[k]["length"]>=3]
    loops=[k for k,r in after.items() if not r["success"] and r["stale"]>=r["w"]+r["h"]
           and r["penalty"]<.15]
    return {"half": early(after)>early(before) and cov(after)<cov(before) and count(after)<=count(before),
            "late":bool(lost),"curve":bool(loops)}


def adjustment(run, reward, seed, original):
    cfg=read(RUNS/run/"config.json")
    replay=f"{run}-RESCORE-{reward.upper()}-{seed}"
    path=REG/(replay+"-result.json")
    register(replay,"Как меняется начисление на тех же поездках?",f"{reward}, {original}, train/dev",
             parent=original,reward=reward,measure="same actions, counterfactual cost; no learning")
    if not path.exists():
        from episodes import penalty
        rr=read(RUNS/original/"result.json")
        selected=rr["selected"]
        items=[]
        for split,filename in [("train","episodes.jsonl"),("dev",selected+"-dev.jsonl")]:
            for line in (RUNS/original/filename).read_bytes().splitlines():
                r=json.loads(line)
                new=penalty(r["steps"],r["w"]+r["h"],reward)
                items.append([split,r["name"],r["steps"],r["success"],r["penalty"],new])
        write(path,dict(columns=["split","map","steps","success","old_penalty","new_penalty"],rows=items))
    finish(replay,"Выполнен пересчёт фиксированных поездок",f"../../results/E-0094/registrations/{path.name}")
    return train(f"{run}-{reward.upper()}-{seed}",cfg["method"],cfg["size"],seed,reward,parent=original)


def decision(old,new,reward):
    base=records(old,read(RUNS/old/"result.json")["selected"])
    alt=records(new,read(RUNS/new/"result.json")["selected"])
    gained=[name for name in base if alt[name]["success"]>base[name]["success"]]
    lost=[name for name in base if alt[name]["success"]<base[name]["success"]]
    large=sorted(r["h"]+r["w"] for r in base.values())[75]
    def indicator(rows):
        if reward=="half":
            return -sum(not r["success"] and r["length"]<=1 for r in rows.values())
        if reward=="curve":
            return -sum(not r["success"] and r["stale"]>=r["w"]+r["h"] and r["penalty"]<.15
                        for r in rows.values())
        return sum(r["success"] for r in rows.values() if r["h"]+r["w"]>=large)
    b,a=indicator(base),indicator(alt)
    return dict(control=old,variant=new,gained=gained,lost=lost,before=b,after=a,
                supports=len(gained)>len(lost) or (len(gained)==len(lost) and a>b))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--wait-first",type=int)
    args=parser.parse_args()
    if args.wait_first:
        # Единственный заранее запущенный опыт. Не подменять ожидание повторным запуском.
        while not (RUNS/"C94-200-Q/result.json").exists():
            import ctypes
            handle=ctypes.windll.kernel32.OpenProcess(0x100000,False,args.wait_first)
            if not handle:
                raise RuntimeError("Initial training process exited without result")
            status=ctypes.windll.kernel32.WaitForSingleObject(handle,1000)
            ctypes.windll.kernel32.CloseHandle(handle)
            if status==0 and not (RUNS/"C94-200-Q/result.json").exists():
                raise RuntimeError("Initial training exited without result")
            time.sleep(2)
    all_runs=[]
    variants=[]
    tested={}
    def test_reward(base,reward):
        tag=(base,reward)
        if tag in tested:
            return
        alt=adjustment(base,reward,BASESEED,base)
        one=decision(base,alt,reward)
        two=None
        if one["supports"]:
            cfg=read(RUNS/base/"config.json")
            control=train(base+"-SEED2",cfg["method"],cfg["size"],SECOND,parent=base)
            second=adjustment(base,reward,SECOND,control)
            two=decision(control,second,reward)
        accepted=bool(two and two["supports"])
        path=REG/(alt+"-decision.json")
        if not path.exists():
            write(path,dict(first=one,second=two,accepted=accepted))
        tested[tag]=accepted
        variants.append(alt)
    for size in SIZES:
        block=[train(f"C94-{size}-{method.upper()}",method,size) for method in METHODS]
        all_runs.extend(block)
        leader=max(block,key=key)
        if validate(str(size),leader):
            return stop("threshold",leader)
        # Для каждого впервые возникшего сигнала берём лучшего по dev представителя.
        for reward in ("half","late","curve"):
            eligible=[r for r in block if signals(r)[reward]]
            if eligible and not any(version==reward for _,version in tested):
                test_reward(max(eligible,key=key),reward)
    ranked=sorted(all_runs,key=key,reverse=True)
    repeats=[]
    for base in ranked[:2]:
        cfg=read(RUNS/base/"config.json")
        repeats.append(train(base+"-SEED2",cfg["method"],cfg["size"],SECOND,parent=base))
    best_repeat=max(repeats,key=key)
    if validate("repeat",best_repeat):
        return stop("threshold",best_repeat)
    best=ranked[0]
    cfg=read(RUNS/best/"config.json")
    test_reward(best,"half")
    pooled=train(best+"-POOL",cfg["method"],cfg["size"],BASESEED,encoder="pool",parent=best)
    candidates=[pooled,*variants]
    additional=max(candidates,key=key)
    if validate("additional",additional):
        return stop("threshold",additional)
    stop("exhausted",None)


def stop(reason,model):
    path=HERE/"stop.json"
    if not path.exists():
        write(path,dict(reason=reason,model=model,utc=now().isoformat()))
    print(reason,model,flush=True)


def single_driver():
    import msvcrt
    if (HERE/"pause.json").is_file():
        print("Серия на паузе по команде пользователя.",flush=True)
        return
    # Блокировка снимается самой ОС даже при аварийном завершении процесса.
    with (HERE/"driver.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        owner=HERE/"driver.json"
        temp=owner.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(pid=os.getpid(),start=now().isoformat(),
                                        executable=sys.executable),indent=2),encoding="utf-8")
        temp.replace(owner)
        if not (HERE/"stop.json").is_file():
            main()


if __name__=="__main__":
    single_driver()

