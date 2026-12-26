"""Эквивалентность семплера, точность логарифмических вероятностей и градиентов."""
from collections import defaultdict
import pickle
import torch
from direction_course import CALIBRATION, FOLDER, HERE, OUT, RotationSchedule, RetrySchedule
from conditional_exploration import after_bump
from protocol import DONORS, SEED, course, digest, read
from policy_impl import Navigator, batch, encode
from maze.grid import destination
from maze.interface import Move

def main():
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    bank.update(read(OUT/"train.json"))
    empty=CALIBRATION/"decisions/uniform-diagnostic.json"
    course.register(empty,dict(eligible=[]))
    cfg=dict(course="retry-rotate",selection_file=empty.name,selection_sha=digest(empty))
    rotation=RotationSchedule(bank,SEED)
    control=RetrySchedule(bank,SEED)
    control.begin_block(dict(cfg,course="retry-uniform"))
    rotation.begin_block(cfg)
    seen=defaultdict(list)
    drawn=0
    for i in range(8000):
        a,old=control.next()
        b,new=rotation.next()
        if new=="rotated":
            assert old=="background" and b in rotation.index[a]
            seen[a].append(b)
            drawn+=1
        elif new=="retry":
            assert old=="retry" and (a,b)==retry_pair
        else:
            assert (a,old)==(b,new)
        if i%10==0:
            control.weak.add(a)
            rotation.weak.add(b)
            retry_pair=a,b
    complete=0
    for parent,history in seen.items():
        for j in range(0,len(history)-7,8):
            assert sorted(history[j:j+8])==sorted(rotation.index[parent])
            complete+=1
    assert complete>500
    restored=pickle.loads(pickle.dumps(rotation))
    restored.begin_block(cfg)
    assert [rotation.next() for _ in range(50)]==[restored.next() for _ in range(50)]
    torch.set_num_threads(1)
    for row in bank["d16"]:
        grid=tuple(row["grid"])
        a=course.locate(grid,"A")
        moves=[destination(grid,a,m) is not None for m in Move]
        if any(moves) and not all(moves):
            first=course.CourseRide(row)
            blocked=course.CourseRide(row)
            clear=course.CourseRide(row)
            blocked.step(moves.index(False))
            clear.step(moves.index(True))
            views=[first.view(),blocked.view(),clear.view()]
            break
    assert [o.moved for o in views]==[None,False,True]
    inputs=batch([encode(o) for o in views],"cpu")
    net=Navigator()
    net.load_state_dict(torch.load(DONORS["grpo"],map_location="cpu",weights_only=True)["state"])
    net.eval()
    temp=torch.tensor([.25,.5,.25])[:,None]
    def gradients(logits):
        logs=logits.log_softmax(1)
        loss=logs[0,0]-logs[1,2]+.5*logs[2,6]
        return logs.detach(),[t.detach() for t in torch.autograd.grad(loss,list(net.parameters()))]
    original,grad=gradients(net(*inputs)/temp)
    handle=after_bump(net)
    calibrated,hook_grad=gradients(net(*inputs)/.25)
    handle.remove()
    delta=(original-calibrated).abs().max().item()
    grad_delta=max((a-b).abs().max().item() for a,b in zip(grad,hook_grad))
    assert delta<1e-6 and grad_delta<1e-6
    course.register(OUT/"schedule-check.json",dict(driver=digest(HERE/"direction_course.py"),hook=digest(HERE/"conditional_exploration.py"),
                  selections=8000,rotated=drawn,complete_orientation_decks=complete,replay=True,
                  restore=50,old_and_new_logp_error=delta,gradient_error=grad_delta))
    print(drawn,complete,delta,grad_delta,flush=True)

if __name__=="__main__":
    main()
