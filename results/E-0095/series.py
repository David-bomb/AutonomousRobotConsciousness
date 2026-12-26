"""Автономные блоки по зарегистрированной матрице E-0095."""
import argparse
from collections import Counter, deque
import gzip
import os
import random
import time
import traceback

import torch
from common import (BUDGET, DEV, HERE, LEGACY, ROOT, SEED, SIZES, VAL_N, VALID_HASH, append, resume_lines,
                    digest, event, lines, matrix_settings, read, save, verified_matrix,
                    evaluation_info, nomination_for, registration)
from block_restore import (apply_state, donor_state, restore_tape, resume_block, initial_weights, checkpoint_binding,
                           check_records, checked_summary, require_plan, verified_candidate)
from learning import LANES, ROLLOUT, Learner
from runtime import Ride, assess_rows, bank, encode, passed, summarize, tensors, train_pool

def register_matrix():
    target=HERE/"matrix.json"
    if target.is_file() or (HERE/"cohort-recheck.json").exists():
        return verified_matrix()
    values=matrix_settings()
    save(target,values)
    event("C95-MATRIX","До обучения","80 конфигураций, 32 набора DQN, два порядка, общий seed 95002. Бюджет на размер 65 536 команд плюс завершение поездок и охват.",target)
    return values


class Deck:
    def __init__(self,current,prior,seed,near):
        self.rng=random.Random(seed)
        self.current=current
        self.prior=prior
        self.near=[r for r in current if r.get("near")] if near else []
        self.queues={}
        self.i=0

    def draw(self,local):
        if self.prior and self.i%10 in (2,5,8):
            label,rows="prior",self.prior
        elif self.near and local<8192 and self.i%2==1:
            label,rows="near",self.near
        else:
            label,rows="current",self.current
        self.i+=1
        if not self.queues.get(label):
            self.queues[label]=self.rng.sample(rows,len(rows))
        return self.queues[label].pop()

def collect(learner,deck,wanted,local):
    active=[]
    paths=[]
    records=[]
    used=0
    while active or used<wanted:
        if used<wanted:
            for _ in range(min(LANES-len(active),wanted-used)):
                ride=Ride(deck.draw(local+used))
                active.append((ride,encode(ride.view()),[]))
        actions,logs=learner.actions([state for _,state,_ in active])
        following=[]
        for (ride,state,path),a,logp in zip(active,actions,logs):
            reward,done=ride.step(a)
            nxt=encode(ride.view())
            path.append([state,a,reward,nxt,done,0,logp,0.])
            if done:
                paths.append(path)
                records.append(ride.record())
            else:
                following.append((ride,nxt,path))
        used+=len(active)
        learner.commands+=len(active)
        active=following
    learner.learn(paths)
    return records

def freeze(net,path):
    tmp=path.with_suffix(".tmp")
    torch.save(dict(encoder="cnn",state={k:v.detach().cpu() for k,v in net.state_dict().items()}),tmp)
    tmp.replace(path)

def snapshot(path,learner,deck,covered,steps,records_size,*,initial):
    track=path.parent/"train.jsonl"
    if not initial or not track.is_file() or track.stat().st_size!=records_size:
        raise ValueError("Cannot bind a checkpoint to an incomplete block")
    binding=checkpoint_binding(path.parent,initial,digest(track))
    tmp=path.with_suffix(".tmp")
    with gzip.open(tmp,"wb",compresslevel=1) as out:
        torch.save(dict(weights=learner.net.state_dict(),optimizer=learner.optim.state_dict(),
                        target=learner.target.state_dict() if learner.target else None,
                        replay=learner.replay,cursor=learner.cursor,credit=learner.credit,
                        commands=learner.commands,updates=learner.updates,loss=learner.last_loss,
                        baseline=learner.baseline,random=learner.rng.getstate(),
                        torch=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),
                        deck=deck,covered=covered,local=steps,records_size=records_size,binding=binding),out)
    tmp.replace(path)

def restore(path,learner,*,expected_weights=None):
    return apply_state(learner,donor_state(path,expected_weights=expected_weights))


def register(folder,rid,purpose,info):
    path=folder/"registered.json"
    expected=registration(HERE,rid,purpose,info)
    if path.exists():
        if read(path)!=expected:
            raise ValueError(f"Changed registration: {path}")
    else:
        save(path,expected)
        event(rid,purpose,info["decision"],path)


def _save_decision(folder,rid,stats):
    """Only called after validation of the plan, every action and the full summary."""
    if stats["episodes"]!=100:
        raise ValueError("Expected 100 official rides")
    reached=stats["successes"]>=50
    decision=dict(threshold_reached=reached,total=100,weights=stats["hash_weights"])
    public=folder/"decision.json"
    if public.exists():
        stored=read(public)
        if stored!=decision or type(stored["threshold_reached"]) is not bool:
            raise ValueError("Saved threshold decision differs from the verified result")
    else:
        save(public,decision)
        event(rid,"Зачёт E-0020","Порог достигнут." if reached else "Порог пока не достигнут.",public)
    return decision


def evaluation_stats(records,rows,purpose,weights,stream):
    stats=summarize(records)
    if purpose=="Валидация этапа":
        stages=sorted({r["stage"] for r in rows})
        stats["stages"]={str(s):passed(s,[r for r in records if r["stage"]==s]) for s in stages}
    stats.update(hash_weights=digest(weights),hash_rides=digest(stream))
    return stats


@torch.no_grad()
def evaluate(net,rows,folder,rid,weights,purpose):
    result=folder/"result.json"
    official=purpose=="Зачёт E-0020"
    stream=folder/"rides.jsonl"
    if official and len(rows)!=100:
        raise ValueError("Expected 100 official maps")
    if (folder/"decision.json").exists() and not result.is_file():
        raise ValueError("Threshold decision without the original result")
    require_plan(folder/"registered.json",stream,result,folder/"decision.json")
    register(folder,rid,purpose,evaluation_info(rows,weights))
    if result.exists() and not stream.is_file():
        raise ValueError("Missing evaluation rides")
    previous=lines(stream) if result.exists() else resume_lines(stream)
    done=check_records(rows,previous,Ride,partial=not result.exists())
    if result.exists():
        saved=checked_summary(result,evaluation_stats(previous,rows,purpose,weights,stream))
        return _save_decision(folder,rid,saved) if official else saved
    net.eval()
    todo=deque(r for r in rows if r["name"] not in done)
    active=[]
    # Memoize the greedy output on identical public snapshots of this frozen policy.
    cache={}
    while todo or active:
        while todo and len(active)<LANES:
            active.append(Ride(todo.popleft()))
        views=[r.view() for r in active]
        missing=list(dict.fromkeys(view for view in views if view not in cache))
        if missing:
            pred=net(*tensors([encode(v) for v in missing])).argmax(1).tolist()
            cache.update(zip(missing,pred))
        keep=[]
        for ride,view in zip(active,views):
            _,finished=ride.step(cache[view])
            if finished:
                record=ride.record()
                append(stream,record)
                previous.append(record)
            else:
                keep.append(ride)
        active=keep
        if len(cache)>8192:
            cache.clear()
    assert len(previous)==len(rows)==len({r["name"] for r in previous})
    stats=evaluation_stats(previous,rows,purpose,weights,stream)
    save(result,stats)
    if official:
        stats=_save_decision(folder,rid,stats)
    else:
        event(rid,purpose,f"Финиши {stats['successes']}/{len(rows)}, столкновения {stats['bump_rate']:.3f}.",result)
    net.train()
    return stats

def train_block(learner,current,prior,stage,tier,out,config_id):
    train_pool(current+prior)
    folder=out/f"s{stage}-n{len(current)}"
    rid=f"{config_id}-S{stage}-N{len(current)}"
    require_plan(folder/"registered.json",*(folder/name for name in
                 ("state.pt.gz","initial.json","train.jsonl","train-result.json","weights.pt")))
    register(folder,rid,"Обучение "+learner.method,dict(config=learner.cfg,stage=stage,tier=tier,
             current=[r["name"] for r in current],review=[r["name"] for r in prior],
             gpu=torch.cuda.get_device_name(),budget=BUDGET,decision=f"{len(current)} карт текущей выборки. После бюджета и охвата — проверка навыка."))
    track=folder/"train.jsonl"
    ctl=folder/"state.pt.gz"
    final=folder/"train-result.json"
    if final.exists():
        resume_block(folder,learner,current,prior,BUDGET)
        return folder,rid
    initial=initial_weights(learner.net.state_dict())
    deck=Deck(current,prior,SEED+2+stage*10+tier,stage==1)
    covered=set()
    local=0
    if ctl.exists():
        state=resume_block(folder,learner,current,prior,BUDGET)
        deck,covered,local=state["deck"],state["covered"],state["local"]
        restore_tape(track,state["records_size"])
    elif track.exists():
        restore_tape(track,0)
    mandatory={r["name"] for r in current}
    start_updates=learner.updates if not local else read(folder/"initial.json")["updates"]
    if not (folder/"initial.json").exists():
        save(folder/"initial.json",dict(updates=start_updates,commands=learner.commands))
    last_saved=local
    while local<BUDGET or not mandatory<=covered:
        before=learner.commands
        records=collect(learner,deck,min(ROLLOUT,max(1,BUDGET-local)) if local<BUDGET else ROLLOUT,local)
        for record in records:
            append(track,record)
            covered.add(record["name"])
        local+=learner.commands-before
        save(folder/"progress.json",dict(commands=local,all_commands=learner.commands,
             updates=learner.updates,covered=len(mandatory&covered),required=len(current),
             wave=summarize(records),last_loss=learner.last_loss,pid=os.getpid(),unix=time.time()))
        if local-last_saved>=8192 or (local>=BUDGET and mandatory<=covered):
            snapshot(ctl,learner,deck,covered,local,track.stat().st_size,initial=initial)
            last_saved=local
    frozen=folder/"weights.pt"
    freeze(learner.net,frozen)
    records=lines(track)
    stats=summarize(records)
    assert stats["commands"]==local
    stats.update(all_updates=learner.updates,updates=learner.updates-start_updates,excess=local-BUDGET,
                 covered=sorted(covered),weights=digest(frozen),state=digest(ctl),tape_sha256=digest(track))
    save(final,stats)
    event(rid,"Обучение завершено",f"{stats['successes']}/{stats['episodes']} финишей, {local} команд, {stats['updates']} обновлений.",final)
    return folder,rid

def run_config(cfg):
    out=HERE/"runs"/cfg["id"]
    result=out/"result.json"
    if result.exists():
        return verified_candidate(HERE,cfg,read(result),assess_rows("dev"))
    learner=Learner(cfg)
    if not (out/"initial.pt").exists():
        out.mkdir(parents=True,exist_ok=True)
        freeze(learner.net,out/"initial.pt")
    train=bank("train")
    stageval=bank("stage")
    groups=[[r for r in train if r["stage"]==s] for s in range(1,7)]
    prior=[]
    adaptive=cfg["schedule"]=="adaptive"
    for stage in range(1,7) if adaptive else [0]:
        for tier in range(len(SIZES[stage-1]) if adaptive else 4):
            if adaptive:
                current=groups[stage-1][:SIZES[stage-1][tier]]
                selection=[r for r in stageval if r["stage"]==stage]
            else:
                current=[r for g,s in zip(groups,SIZES) for r in g[:s[min(tier,len(s)-1)]]]
                selection=stageval
            folder,rid=train_block(learner,current,prior,stage,tier,out,cfg["id"])
            weights=folder/"weights.pt"
            val=evaluate(learner.net,selection,folder/"stage",rid+"-V",weights,"Валидация этапа")
            if adaptive and val["stages"][str(stage)]:
                prior+=current
                break
            if adaptive and tier==len(SIZES[stage-1])-1:
                diag=evaluate(learner.net,current,folder/"diagnosis",rid+"-D",weights,"Диагностика на train")
                missed=[r["name"] for r in lines(folder/"stage/rides.jsonl") if not r["qualified"]]
                res=dict(id=cfg["id"],eligible=False,failed_stage=stage,max_size=len(current),
                         misses=missed,validation=val,train_greedy=diag,training=read(folder/"train-result.json"),
                         bank_checks=digest(HERE/"data/manifest.json"),folder=folder.relative_to(HERE).as_posix())
                save(result,res)
                event(cfg["id"],"Конфигурация закрыта",f"На максимуме этапа {stage} критерий не выполнен. Не зачтено {len(missed)} карт из {len(selection)}. Сохранены поэпизодные причины и жадный контроль train.",result)
                return res
    dev=evaluate(learner.net,assess_rows("dev"),out/"dev",cfg["id"]+"-DEV",weights,"Отбор на dev-100")
    res=dict(id=cfg["id"],eligible=True,score=dev["successes"],collisions=dev["bump_rate"],
             weights=weights.relative_to(HERE).as_posix(),sha256=digest(weights))
    save(result,res)
    return res

def main():
    import msvcrt
    with (HERE/"series.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run_series()


def run_series():
    matrix=register_matrix()["configs"]
    results=[]
    for block in ("baseline","dqn","q","sarsa","ppo","reinforce"):
        group=[c for c in matrix if c["block"]==block]
        eligible=[]
        for cfg in group:
            save(HERE/"live.json",dict(pid=os.getpid(),id=cfg["id"],block=block,started=time.time()))
            res=run_config(cfg)
            results.append(res)
            if res["eligible"]:
                eligible.append(res)
        if eligible:
            nomination=nomination_for(HERE,block,eligible,LEGACY/"policy_impl.py",VALID_HASH)
            chosen=nomination["candidate"]
            f=HERE/chosen["weights"]
            if digest(f)!=chosen["sha256"]:
                raise ValueError("Candidate weights changed")
            dest=HERE/"official"/chosen["sha256"]
            # Registration of the frozen candidate precedes opening the final validation.
            if not (dest/"nomination.json").exists():
                if any((dest/name).exists() for name in ("registered.json","rides.jsonl","result.json","decision.json")):
                    raise ValueError("Missing original nomination")
                save(dest/"nomination.json",nomination)
                event(chosen["id"]+"-N","Кандидат зафиксирован",f"Выбран по dev в блоке {block}.",dest/"nomination.json")
            elif read(dest/"nomination.json")!=nomination:
                raise ValueError("Official nomination mismatch")
            net=None
            if not (dest/"result.json").exists():
                if (dest/"decision.json").exists():
                    raise ValueError("Threshold decision without the original result")
                net=Learner(group[0]).net
                net.load_state_dict(torch.load(f,map_location="cuda",weights_only=True)["state"])
            decision=evaluate(net,assess_rows("official"),dest,chosen["id"]+"-V100",f,"Зачёт E-0020")
            if decision["threshold_reached"]:
                save(HERE/"terminal.json",dict(reason="threshold",candidate=chosen,official=dest.relative_to(HERE).as_posix()))
                return
    assert len(results)==80
    for cfg in matrix:
        if cfg["schedule"]=="mixed":
            result=read(HERE/"runs"/cfg["id"]/"s0-n900/train-result.json")
            assert set(result["covered"])=={r["name"] for r in bank("train")}
    save(HERE/"terminal.json",dict(reason="exhausted",configs=len(results)))

if __name__=="__main__":
    try:
        main()
    except Exception:
        path=HERE/f"error-{time.time_ns()}.txt"
        path.write_text(traceback.format_exc(),encoding="utf-8")
        event("C95-ERROR","Техническое прерывание","Сохранена трассировка для диагностики и отдельной регистрации повтора.",path)
        raise
