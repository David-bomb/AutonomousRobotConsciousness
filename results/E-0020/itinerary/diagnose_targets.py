"""D02 dev-only privileged decomposition of target type and direction."""
import argparse
from collections import Counter
from pathlib import Path

from train import BlindView, Environment, HERE, MOVES, Network, Policy, Status, append, bank, sha
from policy_impl import geometry
import numpy as np
import torch


@torch.no_grad()
def logits(agent,view):
    features,prior=agent.encoder.encode(view)
    return (torch.from_numpy(prior)+agent.net.adjust(torch.from_numpy(features)).squeeze(-1)).numpy()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("a","b"))
    mode=parser.parse_args().mode
    out=HERE/"runs"/("D02"+mode)
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    net=Network()
    weights=HERE/"runs/I02/frozen.pt"
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    append(out/"meta.jsonl",dict(weights=sha(weights),code=sha(Path(__file__))))
    counts=Counter()
    for family,level in bank("dev"):
        env=Environment(level)
        exposed,blind=Policy(net),Policy(net)
        goal=level.goal[1]*len(level.grid[0])+level.goal[0]
        privileged=geometry(level.grid,goal)
        partial=exposed.encoder.geometry
        def mixed(memory,target):
            return (*privileged[:4],partial(memory,target)[4],*privileged[5:])
        exposed.encoder.geometry=mixed
        moves,types=[],[]
        while env.status is Status.RUNNING:
            view=BlindView.observe(env.view)
            actual,estimated=logits(exposed,view),logits(blind,view)
            type_source,turn_source=(actual,estimated) if mode=="a" else (estimated,actual)
            _,kind=np.unravel_index(type_source.argmax(),type_source.shape)
            turn=int(turn_source[:,kind].argmax())
            types.append(str(kind))
            moves.append(str(turn))
            env.step(MOVES[turn])
        counts[env.status.name]+=1
        append(out/"dev.jsonl",dict(name=level.title,family=family,status=env.status.name,
            steps=env.steps,moves="".join(moves),types="".join(types)))
    append(out/"summary.jsonl",dict(counts))
    print(counts)


if __name__=="__main__":
    main()
