from scipy.sparse.csgraph import dijkstra
from common import *


def build(open_y, landmarks):
    a=np.full((11,15),".")
    a[:,[4,9]]="#";a[open_y,4]=".";a[5,9]="."
    a[5,3]="A";a[5,6]="B"
    for (x,y),kind in landmarks:a[y,x]=kind
    r=dict(name="synthetic",grid=["".join(row) for row in a],fuel=40,health=40)
    env=environment(r);v=BlindView.observe(env.view);d=dijkstra(graph(a!="#"),indices=5*15+6,unweighted=True)
    legal=np.array(["#" not in (v.window[1+dy][1+dx],v.window[1][1+dx],v.window[1+dy][1]) for dx,dy in OFFSETS])
    good=np.zeros(8,bool);pos=5*15+3
    good[legal]=d[pos+OFFSETS[legal,0]+15*OFFSETS[legal,1]]==d[pos]-1
    return v,good


if __name__=="__main__":
    out=output("W-MATH-S")
    placements={"both-local":[((2,5),"F"),((3,6),"R")],
                "informative-R":[((2,5),"F"),((5,1),"R")],
                "informative-F":[((2,5),"R"),((5,1),"F")],
                "multiple-R":[((2,5),"F"),((5,1),"R"),((3,6),"R")],
                "absent":[]}
    for tag,landmarks in placements.items():
        worlds=[build(y,landmarks) for y in (1,9)]
        vs,optimal=zip(*worlds)
        assert vs[0].memory==vs[1].memory and vs[0].window==vs[1].window
        assert not np.any(optimal[0]&optimal[1]) and all(mask.any() for mask in optimal)
        sensors=[(v.fuel_distance,v.repair_distance) for v in vs]
        for i,v in enumerate(vs):
            errors=np.array([sum(abs(x-y) for x,y in zip(s,sensors[i]) if x is not None) for s in sensors])
            weights=np.exp(-errors/2);weights/=weights.sum()
            votes=weights@np.stack(optimal)
            informed=tag in ("informative-R","informative-F")
            correct=bool(optimal[i][votes.argmax()])
            if informed:assert weights[i]>.5 and correct and (errors==0).sum()==1
            else:assert np.array_equal(weights,[.5,.5]) and vs[0]==vs[1]
            append(out/"cases.jsonl",dict(tag=tag,y=(1,9)[i],sensors=sensors,errors=errors.tolist(),
                                         exact_worlds=int((errors==0).sum()),weights=weights.tolist(),
                                         optimal=[x.tolist() for x in optimal],votes=votes.tolist(),
                                         chosen=MOVES[votes.argmax()].name,correct=correct))
    write(out/"result.json",dict(cases=10,sensor_kinds=2,noninformative=["both-local","multiple-R","absent"]))
