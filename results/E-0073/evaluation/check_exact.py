"""Registered CG00 small panels. Run only on enumerated synthetic rectangles."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from growth_oracle import Rectangle,compatible,guided_exact,increment,normalized

HERE=Path(__file__).resolve().parent

def mask(rect,pairs):
    return sum(1<<rect.edges.index(tuple(sorted(e))) for e in pairs)

def panels(rect):
    return {"empty":(0,0),
            "one_open_one_wall":(mask(rect,[(0,1)]),mask(rect,[(1,4)])),
            "two_open_one_wall":(mask(rect,[(0,1),(1,4)]),mask(rect,[(0,3)])),
            "mandatory_square":(mask(rect,[(0,1),(1,4),(3,4),(0,3)]),0),
            "isolated_corner":(0,mask(rect,[(0,1),(0,3)]))}

def stat(rect,law):
    z=sum(law.values(),F())
    probs=normalized(law)
    last=(2*rect.height-2)*rect.physical_width+(2*rect.width-2)
    first={}
    for t,p in probs.items():
        for dest,q in rect.first(t,0,last).items():
            first[dest]=first.get(dest,F())+p*q
    return dict(mass=str(z),trees=len(probs),posterior={str(t):str(p) for t,p in sorted(probs.items())},
                first_from_corner={str(k):str(v) for k,v in sorted(first.items())})

def main():
    rect=Rectangle(3,2)
    small=Rectangle(2,2)
    comparisons=0
    report={}
    for alpha in (F(),F(24,25)):
        prior=rect.native(alpha)
        pp=small.native(alpha)
        assert len(pp)==4 and all(p==F(1,4) for p in pp.values())
        for choices in product(range(3),repeat=len(small.edges)):
            opened=sum(1<<i for i,v in enumerate(choices) if v==1)
            walls=sum(1<<i for i,v in enumerate(choices) if v==2)
            result=guided_exact(small,alpha,opened,walls)
            assert result==compatible(pp,opened,walls)
            comparisons+=1
        measures={}
        for name,(o,f) in panels(rect).items():
            result=compatible(prior,o,f)
            assert result==guided_exact(rect,alpha,o,f)
            measures[name]=stat(rect,result)
            measures[name].update(open_mask=o,wall_mask=f)
            comparisons+=1
        # a=0, b=1, c=2, d=3 in the smaller square.
        built=mask(small,[(0,1)])
        wall=mask(small,[(0,2)])
        allowed=increment(small,(0,1),3,built,0,wall,alpha)
        assert len(allowed)==1 and allowed[0][0]==(0,1,3)
        assert allowed[0][-1]==(1+alpha)/2
        assert sum(prior.values())==1 and len(prior)==15
        report[str(alpha)]=dict(panels=measures,first_counterexample_z=str(allowed[0][-1]),
            root_likelihoods_one_open_one_wall=[
                str(sum(compatible(rect.native(alpha,start),*panels(rect)["one_open_one_wall"]).values(),F()))
                for start in range(rect.n)])
    assert report["0"]["panels"]["empty"]["posterior"]!=report["24/25"]["panels"]["empty"]["posterior"]
    # Optional additions on an even-width/even-height original footprint have distinct eligible boundary doors.
    variants=[]
    for tx,ty in product((False,True),repeat=2):
        r=Rectangle(3,2,tx,ty)
        law=r.loops(r.native(F(24,25)))
        cyc=sum((p for t,p in law.items() if t.bit_count()>r.n-1),F())
        assert 0<=cyc<=F(31,50)
        variants.append(dict(tail_x=tx,tail_y=ty,loop_eligible_ids=r.interior,probability_cycle=str(cyc)))
    assert len({tuple(v["loop_eligible_ids"]) for v in variants})==4
    result=dict(exact_comparisons=comparisons,edge_order=rect.edges,growth=report,optional_native_layer=variants,
                code_sha256=sha256((HERE/"growth_oracle.py").read_bytes()).hexdigest())
    with (HERE/"CG00-independent.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
        file.write("\n")
    print("exact",comparisons,"evidence probabilities",
          {k:[v["mass"] for v in rec["panels"].values()] for k,rec in report.items()})

if __name__=="__main__":
    main()
