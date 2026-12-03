"""Check native group keys against the unmodified Python physical environment on sampled worlds."""
from collections import Counter
import ctypes
import json
from precise_controller import HERE, NATIVE, PRIOR, action_groups, common, np, parent, second_values


def materialize(view,cells):
    w,h=len(view.memory[0]),len(view.memory)
    grid=[["." if cells[y*w+x] else "#" for x in range(w)] for y in range(h)]
    for y,line in enumerate(view.memory):
        for x,c in enumerate(line):
            if c in "FR":
                grid[y][x]=c
    x,y=view.position
    grid[y+view.dy][x+view.dx]="B"
    grid[y][x]="A"
    return common.Environment(common.Level.parse("\n".join(["particle",f"{view.fuel} {view.health}",
                *("".join(line) for line in grid)])),health_period=2)


def window_number(view):
    return int("".join("0" if c=="#" else "1" for line in view.window for c in line),2)


def check_world(view,particles,first_actions,keys,counts):
    env=materialize(view,particles)
    assert (env.view.fuel_distance,env.view.repair_distance)==(view.fuel_distance,view.repair_distance)
    for a in first_actions:
        env.reset()
        next_view=env.step(common.MOVES[a])
        assert env.moved
        key=(int(a),1,next_view.fuel_distance,next_view.repair_distance,window_number(next_view))
        assert key in keys and (*key[:1],0,*key[2:4],-1) in keys,key
        counts["first_observations_verified"]+=1
        for phase in (0,1):
            for b in range(8):
                env.reset()
                env.steps=phase
                env.step(common.MOVES[a])
                if env.status is not common.Status.RUNNING:
                    continue
                first_f,first_h=env.fuel,env.health
                second=env.step(common.MOVES[b])
                counts["two_step_physics"]+=1
                if not env.moved:
                    counts["second_collisions"]+=1
                assert second.fuel==(100 if env.moved and second.window[1][1]=="F" else first_f-1)
                assert second.health==(100 if env.moved and second.window[1][1]=="R"
                                       else first_h-int(env.steps%2==0))


def main():
    rows=common.select("original",56,48)
    lib=parent.engine(PRIOR,NATIVE)
    lib.enable_examples.argtypes=[ctypes.c_int]
    lib.copy_example.argtypes=[ctypes.c_int,np.ctypeslib.ndpointer(dtype="uint8",flags="C_CONTIGUOUS"),parent.INT]
    lib.copy_example.restype=ctypes.c_int
    counts=Counter()
    details=[]
    for row in rows[:12]:
        env=common.env_for(row)
        prev=(None,None)
        trip=json.loads((HERE/"physical-mixed"/(row["name"]+".json")).read_bytes())["trips"]["plan-old"]
        for action in trip["actions"][:50]:
            view=env.view
            lib.enable_examples(1)
            data=second_values(view,prev)
            if data is not None:
                keys={tuple(meta) for meta,_ in action_groups()}
                size=len(view.memory)*len(view.memory[0])
                cells,labels=np.zeros(size,dtype="uint8"),np.zeros(3,dtype="i4")
                verified=0
                for j in range(3):
                    n=lib.copy_example(j,cells,labels)
                    if n==0:
                        break
                    assert n==size
                    check_world(view,cells,np.flatnonzero(data[0][0]),keys,counts)
                    counts["particle_worlds"]+=1
                    verified+=1
                if verified:
                    details.append([row["name"],env.steps,verified])
                    break
            prev=(view.fuel_distance,view.repair_distance)
            env.step(common.MOVES[int(action)])
    lib.enable_examples(0)
    assert len(details)>=6
    common.write(HERE/"particle-audit.json",dict(counts=counts,examples=details))
    print(counts,flush=True)


if __name__=="__main__":
    main()
