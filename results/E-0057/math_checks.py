import numpy as np

from grammar import candidates, completions, first_costs, fit, select
from policy_impl import BlindView, MOVES


def fixture(rows, pos, goal):
    x,y = pos
    win = tuple("".join(rows[j][i] if 0<=i<len(rows[0]) and 0<=j<len(rows) else "#"
                        for i in range(x-1,x+2)) for j in range(y-1,y+2))
    assert not any("?" in line for line in win)
    return BlindView(rows,win,pos,goal[0]-x,goal[1]-y,None,None,None,None)


def fixtures():
    rows = (".F....?????????", ".?"+13*"?", ".??????###?????", "...............",
            "###########????", "###########????", ".........B....R")
    pos,goal = (8,3),(9,6)
    view = fixture(rows,pos,goal)
    matches = fit(rows,goal)
    assert matches and {m.kind for m in matches} == {"terraces"}
    motif = select(matches,pos)
    assert all(m.frame == 0 for m in matches)
    broken = list(rows)
    for stop in "?#":
        broken[2] = stop+rows[2][1:]
        assert not any(m.kind=="terraces" for m in fit(tuple(broken),goal))
    for rotate in (tuple(map("".join,zip(*rows))),tuple(s[::-1] for s in rows)):
        target = next((x,y) for y,s in enumerate(rotate) for x,c in enumerate(s) if c=="B")
        others = fit(rotate,target)
        assert others and all(m.kind==motif.kind and m.score==motif.score for m in others)
    fields = [completions(rows,goal,motif,b) for b in (False,True)]
    assert np.array_equal(np.sort(fields[0],axis=0), np.sort(fields[1],axis=0))
    known = np.frombuffer("".join(rows).encode(),np.uint8) != ord("?")
    assert np.all(fields[0][:,known] == fields[0][0,known])
    cells = np.frombuffer("".join(rows).encode(),np.uint8)
    assert np.isinf(fields[0][:,cells==ord("#")]).all()
    assert (fields[0][:,known & (cells!=ord("#"))]==1).all()
    joint = []
    for road,_ in motif.options:
        joint.append([int(np.all(f[:,list(road)]==1,axis=1).sum()) for f in fields])
    assert any(a!=b for a,b in joint)
    a,legal = first_costs(view,goal,motif,False)
    b,legal2 = first_costs(view,goal,motif,True)
    assert np.array_equal(legal,legal2)
    different = [i for i in np.flatnonzero(legal) if (a[:,i]!=b[:,i]).any()]
    assert different
    idx = int(different[0])

    def baffle(prefix):
        drawing = ("?."+"?"*9,"..?????????",prefix,"..?????????","???????????",
                   "####???????","???????????","???????????")
        return [m for m in candidates(drawing,0,0,11) if m.kind=="baffles" and m.center2[1]==4]

    assert not baffle("??.???.####")
    partial = baffle("????.??####")
    assert partial and len(partial[0].options)>1
    framed = tuple(["#"*(len(rows[0])+2),*["#"+s+"#" for s in rows],"#"*(len(rows[0])+2)])
    interior = candidates([s[1:-1] for s in framed[1:-1]],0,1,len(framed[0]))
    fm = next(m for m in interior if m.kind=="terraces")
    ff = completions(framed,(goal[0]+1,goal[1]+1),fm,False)
    assert np.isinf(ff.reshape(8,len(framed),-1)[:,[0,-1],:]).all()
    assert not fit(("???","?.?","???"),(2,2))
    return dict(motif=motif.kind,score=motif.score,open_joint_pairs=joint,
                marginal_equal=True,checked_command=MOVES[idx].name,
                structured_costs=a[:,idx].tolist(),permuted_costs=b[:,idx].tolist(),
                partial_gate_options=len(partial[0].options),unseen_spur_rejected=True,
                walled_spur_rejected=True,frame_and_open_edge=True)
