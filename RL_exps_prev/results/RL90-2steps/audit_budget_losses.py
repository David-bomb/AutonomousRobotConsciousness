"""Decompose the 98 last viable decisions using independent physics and public range bounds."""
from collections import Counter
import ctypes as ct
import json

from prepare_wave3 import HERE, ROOT, SURVEY, digest, encode, put
from audit_fuel_gradient import Board, Trip, goal_dist


def impossible(goal, f, r, fuel, repair_moves):
    return (goal > fuel and f > fuel) or (goal > repair_moves and r > repair_moves)


def main():
    dll = SURVEY/"next_readings.dll"
    fn = ct.CDLL(str(dll)).next_readings
    fn.argtypes = [ct.c_char_p]+[ct.c_int]*10+[ct.POINTER(ct.c_int)]
    fn.restype = ct.c_int
    states = json.loads((SURVEY/"failure-gradients.json").read_bytes())["maps"]
    rows = (ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    outputs = []
    for state in states:
        index = state["index"]
        row = json.loads(rows[index])
        ref = json.loads((SURVEY/"late-opportunity-data"/f"{index:05}.json").read_bytes())
        assert row["geometry"] == ref["geometry"] == state["geometry"]
        moves = bytes.fromhex(ref["base"]["actions"])
        b = Board(row)
        trip = Trip(b)
        prev = b.start
        pf = pr = -1
        for a in moves[:state["step"]]:
            prev = trip.p
            _,_,_,_,_,pf,pr,_,_ = trip.snapshot()
            trip.step(a)
        _,_,_,fuel,health,fd,rd,_,_ = trip.snapshot()
        direct = goal_dist(b)
        truth, public, details = [], [], []
        for a,q in enumerate(b.table[trip.p]):
            moved = q!=trip.p
            f = 100 if moved and b.tiles[q]=="F" else fuel-1
            corrected = moved and b.tiles[q]=="R"
            h = 100 if corrected else health-trip.n%2
            repair = 2*h-(1-trip.n%2)
            best_repair = max(2*(100 if corrected else health-phase)-(1-phase) for phase in (0,1))
            nF, nR = [b.lengths[k][q] for k in "FR"]
            out=(ct.c_int*3)()
            assert fn(bytes(trip.memory),b.width,b.height,trip.p,prev,q,b.goal,fd,rd,pf,pr,out)
            possible_f = [fd+n for n in (-1,0,1) if out[0] & (1<<(n+1))]
            possible_r = [rd+n for n in (-1,0,1) if out[1] & (1<<(n+1))]
            assert nF in possible_f and nR in possible_r and out[2]<=direct[q]
            terminal = q!=b.goal and (f==0 or h==0)
            terminal_public = q!=b.goal and (f<=0 or best_repair<=0)
            dead = q!=b.goal and (terminal or impossible(direct[q],nF,nR,f,repair))
            certified = q!=b.goal and (terminal_public or impossible(out[2],min(possible_f),min(possible_r),f,best_repair))
            assert not certified or dead
            assert not dead or a not in state["viable"]
            truth.append(dead)
            public.append(certified)
            details.append([f,repair,nF,nR,direct[q],possible_f,possible_r,out[2]])
        own = moves[state["step"]]
        outputs.append(dict(index=index,geometry=row["geometry"],tier=row["tier"],phase=state["phase"],step=state["step"],
                            own=own,viable=state["viable"],budget_dead=truth,public_dead=public,
                            per_move=details,own_known=public[own],own_true=truth[own]))
    groups={}
    for r in outputs:
        for key in ("all",r["tier"],r["phase"]):
            group=groups.setdefault(key,Counter())
            group.update(maps=1,true_budget_loss=r["own_true"],public_budget_loss=r["own_known"],
                         budget_identifies_all=sum(r["budget_dead"])==8-len(r["viable"]),
                         public_identifies_all=sum(r["public_dead"])==8-len(r["viable"]))
    put(SURVEY/"budget-loss-audit.json",encode(dict(groups=groups,states=outputs,native=digest(dll),
        independent=digest(HERE/"verify-wave4/review.py"),
        fields="remaining fuel, remaining repair moves at actual parity, true next F, true next R, true distance B, public F set, public R set, optimistic distance B")))
    components=Counter()
    for r in outputs:
        fleft,hleft,f,rng,goal,sf,sr,optimistic=r["per_move"][r["own"]]
        components.update(exact=int(impossible(goal,f,rng,fleft,hleft)),
                          true_ranges_optimistic_exit=int(impossible(optimistic,f,rng,fleft,hleft)),
                          true_exit_public_ranges=int(impossible(goal,min(sf),min(sr),fleft,hleft)),
                          optimistic_exit_public_ranges=int(impossible(optimistic,min(sf),min(sr),fleft,hleft)))
    put(SURVEY/"budget-loss-components.json",encode(dict(states=len(outputs),counts=components,
        source=digest(SURVEY/"budget-loss-audit.json"),repair_phase="actual phase held fixed across four comparisons")))
    print({k:dict(v) for k,v in groups.items()},flush=True)


if __name__=="__main__":
    main()
