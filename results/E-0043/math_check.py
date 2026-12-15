"""Registered unit cases for the stopping priority and half-rate wear."""
from common import RUNS, Environment, Level, MOVES, Status, write


def main():
    out=RUNS/"U-MATH";out.mkdir(parents=True,exist_ok=False)
    cases=[]
    east=next(m for m in MOVES if m.value==(1,0))
    for kind in ("F","R"):
        for phase in (0,1):
            for h in (1,2,3):
                for extra in (-1,0,1):
                    for endpoint in ("B",kind):
                        # Start far enough ahead to establish real odd/even step count.
                        budget=h if kind=="F" else 2*h-phase
                        distance=budget+extra
                        if distance<1:continue
                        road="A"+"."*(phase+distance-1)+endpoint+("."*2+"B" if endpoint!="B" else "")
                        fuel=h+phase if kind=="F" else 99
                        health=h if kind=="R" else 99
                        env=Environment(Level.parse(f"boundary\n{fuel} {health}\n{road}"))
                        for _ in range(phase):env.step(east)
                        for _ in range(distance):
                            if env.status is not Status.RUNNING:break
                            env.step(east)
                        attained=env.position==(phase+distance,0)
                        if attained!=(distance<=budget):raise RuntimeError((kind,phase,h,extra,endpoint))
                        if attained and endpoint!="B" and getattr(env,"fuel" if kind=="F" else "health")!=100:
                            raise RuntimeError("service priority mismatch")
                        if attained and endpoint=="B" and env.status is not Status.SUCCESS:
                            raise RuntimeError("goal priority mismatch")
                        cases.append(dict(resource=kind,phase=phase,stock=h,budget=budget,distance=distance,
                                          endpoint=endpoint,reached=attained,status=env.status.name))
    write(out/"results.json",dict(matched=len(cases),cases=cases))


if __name__=="__main__":
    main()
