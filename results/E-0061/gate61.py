import multiprocessing as mp
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
from actor61 import Actor,BlindView,Geometry,MOVES,np,pack,torch
from common61 import HERE,PINS,RUNS,allowed_bank,begin,env_for,panel_names,save_weights,secure,setup,sha,write
from roll61 import evaluate


def main():
    out=begin("H00",{HERE/f for f in ("gate61.py","common61.py","roll61.py","prepare61.py")})
    for path in PINS:secure(path)
    setup();torch.manual_seed(61003);net=Actor().eval();save_weights(net,out/"initial.pt")
    obs=BlindView((".......",)*7,("...","...","..."),(2,2),3,0,None,None,None,None)
    g=Geometry(obs)
    f=g.query([3*g.w+4])
    assert abs(float(f[0,1,0])-float(f[0,5,0]))<1e-6 and f[0,1,0]==0
    assert len(g.public()[0])==1
    wall=BlindView((".......",)*2+("...#...",)+(".......",)*4,("...","..#","..."),(2,2),3,0,None,None,None,None)
    mask=Geometry(wall).legal
    assert not mask[[1,4,5]].any()
    row=dict(name="h00",fuel=14,health=20,grid=["#######","#A...B#","#######"])
    one,two=[BlindView.observe(env_for(dict(row,fuel=v)).view) for v in (14,65)]
    assert one==two
    def enc(view):return Geometry(view).public()[1:]
    def act(view,suffix):
        inputs=enc(view)
        with torch.no_grad():return inputs,net(*pack([inputs],"cpu"))[0].numpy()
    old,p=act(one,[1,1,1,1])
    new,q=act(two,[1,3,1])
    assert all(np.array_equal(a,b) for a,b in zip(old,new)) and np.array_equal(p,q)
    # D4 preserves both Euclidean and Chebyshev radii, arbitrary address orientations do not.
    from prepare61 import alternatives
    inv=alternatives(g,(2,1),{(4,3)})
    assert inv and all(max(abs(k%g.w-2),abs(k//g.w-2))==2 and (k%g.w-2)**2+(k//g.w-2)**2==5 for k in inv)
    panels=panel_names()
    assert len(set(panels["fit"])&set(panels["held"]))==0
    assert len(allowed_bank("panel"))==1700 and len(allowed_bank("rl"))==7200
    write(out/"checks.json",dict(weight=sha(out/"initial.pt"),fields=list(BlindView.__dataclass_fields__),
         geometry=["equal east/southeast","side wall","no services","D4 radii"],
         public_invariance=["different starting fuel","different future outcome"],panel={k:len(v) for k,v in panels.items()}))
    with mp.get_context("spawn").Pool(3,initializer=setup) as pool:
        evaluate(pool,out,"initial",out/"initial.pt")


if __name__=="__main__":main()
