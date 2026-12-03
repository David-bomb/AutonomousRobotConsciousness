"""Независимая проверка публичного H24. Читает не более первых восьми строк train."""
import argparse
from collections import Counter, deque
from contextlib import ExitStack
from dataclasses import asdict, replace
from hashlib import sha256
from importlib import util
from itertools import islice
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import traceback
from unittest.mock import patch

import numpy as np

DIP = Path(os.getenv("DIPLOM_ROOT", "C:/Users/David/University/Diplom")).resolve()
LAB = Path(os.getenv("LAB_ROOT", "C:/Users/David/pers_projects/Codex_research_lab")).resolve()
SRC = LAB / "projects/diplom-rl90-belief-rollout/closed-loop-worlds"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(DIP))
from maze.environment import Environment, Status
from maze.interface import Move, Observation
from maze.levels import Level

MOVES = tuple(Move)
def digest(b):
    return sha256(b).hexdigest()


def seal():
    spec = json.loads((SRC/"seal.json").read_bytes())
    # Пути с '..' зарегистрированы относительно места поставки в дереве Diplom.
    logical = DIP/"results/RL90-2steps/belief/closed-loop-worlds"
    files = {}
    for name, expected in spec["files"].items():
        path = ((logical if name.startswith("../") else SRC)/name).resolve()
        actual = digest(path.read_bytes())
        assert actual == expected, (path, actual, expected)
        files[path] = actual
    return files


def distances(flat, w, p):
    """Независимый обход восьми соседей с проверкой двух боковых клеток диагонали."""
    h=len(flat)//w
    queue=deque([(p,0)])
    visited={p}
    first={}
    while queue:
        (x,y),d=queue.popleft()
        tile=chr(flat[y*w+x])
        if tile in "FR":first.setdefault(tile,d)
        if len(first)==2:break
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                q=(x+dx,y+dy);xx,yy=q
                if q in visited or not (0<=xx<w and 0<=yy<h):continue
                if 35 in (flat[yy*w+xx],flat[y*w+xx],flat[yy*w+x]):continue
                visited.add(q);queue.append((q,d+1))
    return tuple(first.get(s) for s in "FR")


def physics():
    # Два столкновения, F, R и выход при исчерпании топлива.
    e=Environment(Level.parse("demo\n4 3\n#######\n#AFR.B#\n#######"))
    e.step(Move.NORTH);assert (e.position,e.fuel,e.health,e.moved)==((1,1),3,3,False)
    e.step(Move.NORTH);assert (e.fuel,e.health,e.moved)==(2,2,False)
    e.step(Move.EAST);assert (e.fuel,e.health,e.refuels)==(100,2,1)
    e.step(Move.EAST);assert (e.fuel,e.health,e.repairs)==(99,100,1)
    e=Environment(Level.parse("goal\n2 1\n#####\n#A.B#\n#####"))
    e.step(Move.EAST);e.step(Move.EAST)
    assert (e.fuel,e.health,e.status)==(0,0,Status.SUCCESS)


def check_sample(twin_request=None):
    os.environ["DIPLOM_ROOT"]=str(DIP)
    allowed=seal()
    # Сначала читается максимум 8 строк. Ни банк, ни файловый объект не передаются политике.
    with (DIP/"results/E-0016/data/train.jsonl").open("rb") as f: raw=list(islice(f,8))
    rows=list(map(json.loads,raw))
    blob=(SRC/"h24-selection.json").read_bytes()
    assert json.loads(blob)=={"horizon":24,"threshold":.5}
    loaded=set()
    def audit(event,args):
        if event not in ("open","ctypes.dlopen") or not isinstance(args[0],(str,bytes)):return
        requested=Path(os.fsdecode(args[0]))
        if event=="ctypes.dlopen" and len(requested.parts)==1 and not requested.exists():
            if (Path(os.environ["SystemRoot"])/"System32"/requested).is_file():return
        p=requested.resolve()
        if p in (Path(__file__).resolve(),SRC/"seal.json"):return
        if p.is_relative_to(DIP/"venv") or not any(p.is_relative_to(r) for r in (LAB,DIP)):return
        if p.suffix==".pyc" and p.parent.name=="__pycache__":
            p=p.parent.parent/(p.name.split(".")[0]+".py")
        if p.suffix in (".dll",".py",".pt",".json",".jsonl",".bin",".sqlite",".npz"):
            if p not in allowed:raise AssertionError(f"File outside the seal: {p}")
            loaded.add(str(p.relative_to(DIP) if p.is_relative_to(DIP) else p.relative_to(LAB)).replace("\\","/"))
    sys.addaudithook(audit)
    spec=util.spec_from_file_location("independent_h24",SRC/"belief_rollout_entry.py")
    entry=util.module_from_spec(spec);spec.loader.exec_module(entry)
    if twin_request:
        # Отдельный процесс без обёрток и прогретых кэшей. Изменена только скрытая дорога.
        i,x,y,*actions=twin_request
        row=rows[i];grid=list(row["grid"])
        assert grid[y][x] in ".#"
        grid[y]=grid[y][:x]+("." if grid[y][x]=="#" else "#")+grid[y][x+1:]
        level=Level.parse("\n".join(["independent twin",f"{row['fuel']} {row['health']}",*grid]))
        twin=Environment(level,limit=8*len(grid)*len(grid[0])+101)
        policy=entry.load(blob)
        for a in actions:
            policy.scores(twin.view)
            twin.step(MOVES[a])
        history=policy.pair;before=pickle.dumps(vars(twin))
        scores=policy.scores(twin.view)
        assert pickle.dumps(vars(twin))==before
        return dict(scores=scores.tolist(),history=history,observation=digest(pickle.dumps(asdict(twin.view))),
                    true_grid=digest("".join(level.grid).encode()))
    impl=entry._impl
    native_sim=impl.simulated
    original_future=impl.future
    original_action=impl.action
    original_step=Environment.step
    counts=Counter();phases=Counter();trace=[];witness={};negative={};world_records=[]
    actual=None;seen_pairs=[]

    def action(view,pair,horizon,threshold):
        seen_pairs.append(pair)
        return original_action(view,pair,horizon,threshold)

    def simulated(flat,v,pair):
        env=native_sim(flat,v,pair);w=len(v.memory[0])
        dx,dy=v.last_move.value if v.moved else (0,0)
        old=(v.position[0]-dx,v.position[1]-dy)
        assert distances(flat,w,v.position)==(v.fuel_distance,v.repair_distance)
        if None not in pair:assert distances(flat,w,old)==pair
        assert all(a=="?" or ord(a)==b for a,b in zip("".join(v.memory),flat,strict=True))
        assert env is not actual and env._memory is not actual._memory and env.view==v
        counts["accepted_worlds"]+=1
        world_records.append(dict(sha256=digest(flat),position=v.position,previous_position=old,
                                  distances_now=distances(flat,w,v.position),distances_before=distances(flat,w,old)))
        if not witness and None not in pair:
            witness.update(view=v,flat=flat,world=digest(flat))
        return env

    def future(env,view,pair,phase,first,handle,horizon):
        before=pickle.dumps(vars(env))
        steps_before=counts["simulated_steps"]
        r=original_future(env,view,pair,phase,first,handle,horizon)
        assert before==pickle.dumps(vars(env)) and horizon==24
        length=counts["simulated_steps"]-steps_before
        assert 1<=length<=horizon
        counts["longest_future"]=max(counts["longest_future"],length)
        phases[str(phase)]+=1
        return r

    def simulated_step(e,move):
        assert e is not actual and e._memory is not actual._memory
        counts["simulated_steps"]+=1
        return original_step(e,move)

    def score(c,e,expected):
        before=pickle.dumps(vars(e));old_view=e.view;old_memory=e._memory
        seen_pairs.clear()
        with patch.object(Environment,"step",simulated_step):
            q=c.scores(e.view)
        assert seen_pairs==[expected] and c.pair==(e.view.fuel_distance,e.view.repair_distance)
        assert before==pickle.dumps(vars(e)) and e.view is old_view and e._memory is old_memory
        assert q.shape==(8,) and np.isfinite(q).all() and set(q)=={0.,1.} and sum(q)==1.
        counts["real_state_byte_checks"]+=1
        return q

    with ExitStack() as st:
        for name,fn in (("action",action),("simulated",simulated),("future",future)):
            st.enter_context(patch.object(impl,name,fn))
        for i,row in enumerate(rows):
            level=Level.parse("\n".join(["train",f"{row['fuel']} {row['health']}",*row["grid"]]))
            actual=Environment(level);policy=entry.load(blob);assert policy.pair==(None,None)
            fresh=entry.load(blob);assert fresh is not policy and fresh.pair==(None,None)
            prefix=[];previous=None;last_view=None
            for step in range(64):
                if actual.status!=Status.RUNNING:break
                view=actual.view;old=pickle.dumps(asdict(view))
                q=score(policy,actual,(None,None) if previous is None else previous)
                assert np.array_equal(q,score(fresh,actual,(None,None) if previous is None else previous))
                assert pickle.dumps(asdict(view))==old
                a=int(np.argmax(q));trace.append([i,step,a,digest(q.tobytes())])
                if witness and witness["view"]==view:
                    # Второй настоящий уровень отличается скрытой клеткой, именем и лимитом.
                    # Воспроизводим префикс и проверяем равенство обоих действительных снимков.
                    for pos,s in enumerate("".join(view.memory)):
                        x,y=pos%len(view.memory[0]),pos//len(view.memory[0])
                        if s!="?" or not 0<x<len(view.memory[0])-1 or not 0<y<len(view.memory)-1:continue
                        grid=list(level.grid);row0=grid[y];tile=row0[x]
                        if tile not in ".#":continue
                        grid[y]=row0[:x]+("." if tile=="#" else "#")+row0[x+1:]
                        twin=Environment(replace(level,title="twin",grid=tuple(grid)),limit=actual.limit+101)
                        twin_prev=None
                        for move in prefix:
                            twin_prev=twin.view;twin.step(move)
                        if twin.view!=view or twin_prev!=last_view:continue
                        clone=entry.load(blob);clone.scores(twin_prev)
                        twin_bytes=pickle.dumps(vars(twin))
                        assert np.array_equal(q,score(clone,twin,previous)) and twin_bytes==pickle.dumps(vars(twin))
                        negative["hidden_twin"]=[x,y,tile]
                        break
                    assert "hidden_twin" in negative
                    w=witness["flat"];idx=next(j for j,b in enumerate("".join(view.memory)) if b=="#")
                    try:native_sim(w[:idx]+b"."+w[idx+1:],view,previous)
                    except AssertionError:negative["inconsistent_visible_rejected"]=True
                    try:native_sim(w,view,(previous[0]+7,previous[1]))
                    except AssertionError:negative["inconsistent_previous_rejected"]=True
                    assert all(negative.values()) and len(negative)==3
                    # По договору reset — загрузка весов заново. Повторное использование проверяем отдельно.
                    stale=policy.pair;actual.reset();seen_pairs.clear()
                    with patch.object(impl,"simulated",native_sim),patch.object(impl,"future",original_future):
                        try:
                            negative["reused_call_scores"]=policy.scores(actual.view).tolist()
                        except Exception as exc:
                            frame=traceback.extract_tb(exc.__traceback__)[-1]
                            negative["reused_call_exception"]=[type(exc).__name__,Path(frame.filename).name,frame.name,frame.lineno]
                    assert seen_pairs==[stale]
                    assert stale!=(None,None)
                    new=entry.load(blob);first_again=score(new,actual,(None,None))
                    first_digest=next(r[3] for r in trace if r[:2]==[i,0])
                    assert digest(first_again.tobytes())==first_digest
                    negative["reused_instance_received"]=list(stale)
                    return dict(seal=digest((SRC/"seal.json").read_bytes()),sealed_files=len(allowed),
                                loaded=sorted(loaded),read_train_prefix_sha256=digest(b"".join(raw)),map_number=i+1,
                                step_before_action=step,phases=dict(phases),counts=dict(counts),negative=negative,
                                history=previous,observation=digest(pickle.dumps(asdict(view))),true_grid=digest("".join(level.grid).encode()),
                                worlds=world_records,hypothetical_grid=witness["world"],scores=q.tolist(),trace=trace)
                previous=(view.fuel_distance,view.repair_distance);last_view=view
                prefix.append(MOVES[a]);actual.step(MOVES[a])
    raise RuntimeError("No ordinary trigger in the first eight training prefixes")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--child",action="store_true")
    parser.add_argument("--twin",type=int,nargs="+")
    args=parser.parse_args()
    if args.child or args.twin:
        physics();print(json.dumps(check_sample(args.twin),sort_keys=True))
    else:
        command=[sys.executable,"-B",str(Path(__file__).resolve()),"--child"]
        a,b=[json.loads(subprocess.check_output(command,text=True)) for _ in range(2)]
        assert a==b and a["counts"]["simulated_steps"]>0 and set(a["phases"])=={"0","1"}
        i=a["map_number"]-1;x,y,_=a["negative"]["hidden_twin"]
        actions=[r[2] for r in a["trace"] if r[0]==i][:-1]
        replay=command[:-1]+["--twin",*map(str,[i,x,y,*actions])]
        twin=json.loads(subprocess.check_output(replay,text=True))
        assert all(twin[k]==a[k] for k in ("scores","observation","history")) and twin["true_grid"]!=a["true_grid"]
        a.update(cold_processes=2,cold_uninstrumented_twin=twin,synthetic_physics="passed",python=sys.version.split()[0],numpy=np.__version__,
                 test_sha256=digest(Path(__file__).read_bytes()))
        (HERE/"result.json").write_text(json.dumps(a,indent=2)+"\n",encoding="utf8")
        print(a["map_number"],a["step_before_action"],a["counts"],a["phases"])
