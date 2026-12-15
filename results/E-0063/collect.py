import numpy as np
from common import append,dump,environment,model,splits,start
from maze.environment import Status
from policy_impl import BlindView,GuardedPolicy,MOVES
from inference import features


def main():
    out = start("IV00",63001)
    net = model()
    groups = splits()
    dump(out/"split.json",{k:[r["name"] for r in rows] for k,rows in groups.items()})
    for group,rows in groups.items():
        all_x,all_y = [],[]
        for r in rows:
            scene = environment(r)
            actor = GuardedPolicy(net.guard)
            moves = []
            while scene.status is Status.RUNNING:
                v = BlindView.observe(scene.view)
                action = actor(v)
                i = MOVES.index(action)
                if scene.steps%2==0:
                    xy = v.position
                    goal = xy[0]+v.dx,xy[1]+v.dy
                    all_x.append(features(v.memory,xy,goal,[(v.fuel_distance,v.repair_distance)])[0])
                    all_y.append(i)
                moves.append(str(i))
                scene.step(action)
            append(out/f"{group}.jsonl",dict(name=r["name"],family=r["family"],status=scene.status.name,
                   moves="".join(moves),steps=scene.steps,refuels=scene.refuels,repairs=scene.repairs))
        np.savez_compressed(out/f"{group}.npz",x=np.stack(all_x),y=np.array(all_y,np.int64))


if __name__=="__main__":
    main()
