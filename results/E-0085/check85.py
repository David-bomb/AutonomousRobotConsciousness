"""Exhaustive short prefixes and their first-move masses on small public boards."""
from itertools import product
from addressed85 import Actor, Model, decode,graph,normalized
from common85 import BlindView, MOVES, E41, admitted, env, np, output, save, torch
from maze.grid import destination


def exact(board,weights,probs,target,horizon):
    h,w=board.shape
    c=(w//2,h//2)
    aim=(c[0]+int(target[0]),c[1]+int(target[1]))
    # This independent walk uses the public optimistic grid and the native corner rule.
    grid=tuple("".join("#" if v in (0,2) else "B" if v==6 else "." for v in row) for row in board)
    raw=np.zeros(8)
    def visit(p,t,first,mass,component):
        if t==horizon or (t and (p==aim or grid[p[1]][p[0]]=="B")):
            raw[first]+=mass
            return
        for a,move in enumerate(MOVES):
            step=destination(grid,p,move)
            if step is not None and probs[component,t,a]>0:
                visit(step,t+1,first if t else a,mass*probs[component,t,a],component)
    for z,weight in enumerate(weights):
        visit(c,0,0,float(weight),z)
    return raw


def main():
    out=output("AP-MATH")
    rng=np.random.default_rng(85010)
    cases=[]
    for sample,horizon in product(range(5),range(1,5)):
        board=rng.choice([1,2,3],size=(9,9),p=[.2,.25,.55])
        board[4,4]=3
        board[4,6]=6
        target=np.array([[0,1],[2,0],[20,20]])
        weights=rng.dirichlet(np.ones(4),size=3)
        p=rng.dirichlet(np.ones(8),size=(3,4,8))
        if sample==0:
            p[:]=p[:,:1]
        if sample==1:
            weights[:]=[1,0,0,0]
        if sample==2:
            p[:,:,1:]=0
            p[:,:,1:,4]=1
        vals={}
        for mode in ("single","joint","independent"):
            depth=1 if mode=="single" else horizon
            raw=decode(board,weights,p,target,mode,horizon)
            if mode=="independent":
                mix=np.ones((3,1))
                q=(weights[:,:,None,None]*p).sum(1,keepdims=True)
            else:
                mix,q=weights,p
            check=np.stack([exact(board,m,ps,t,depth) for m,ps,t in zip(mix,q,target)])
            error=np.max(np.abs(raw-check))
            assert error<1e-10,(sample,mode,horizon,error)
            vals[mode]=raw
            cases.append(dict(board=sample,mode=mode,horizon=horizon,max_error=float(error)))
        if horizon==1 or sample in (0,1):
            assert np.allclose(vals["joint"],vals["independent"],atol=1e-12)
        if horizon==1:
            assert np.allclose(vals["single"],vals["joint"],atol=1e-12)
    # Four mixture modes representing two motion sequences from the reviewer's example.
    board=np.zeros((5,5),np.uint8)
    board[1,2:4]=3
    board[2,2:5]=[3,3,6]
    weights=np.array([[.2,.2,.3,.3]])
    probs=np.zeros((1,4,8,8))
    probs[0,:2,:,1]=1
    probs[0,2:,:,0]=1
    probs[0,2:,1,0]=0
    probs[0,2:,1,4]=1
    target=np.array([[2,0]])
    joint=decode(board,weights,probs,target,"joint",2)
    solo=decode(board,weights,probs,target,"independent",2)
    assert joint.argmax()==1 and solo.argmax()==0,(joint,solo)
    _,legal=graph(np.full((3,3),2))
    fallback=normalized(np.zeros((1,8)),legal[4])
    assert fallback.argmax()==0 and fallback.sum()==1
    torch.manual_seed(85002)
    torch.set_num_threads(1)
    model=Model()
    model.service.load_state_dict(torch.load(admitted(E41),map_location="cpu",weights_only=True))
    actor=Actor(model)
    actions=[]
    for rows in (["A.B"],["AFR.F.RB","........"],["A..#F","..B#R"]):
        state=env(dict(name="fixture",grid=rows,fuel=93,health=91))
        view=BlindView.observe(state.view)
        first=actor(view)
        assert Actor(model)(view)==first
        actions.append(MOVES.index(first))
        if rows[0][1]=="F":
            state.step(MOVES[1])
            assert BlindView.observe(state.view).fuel_distance==0
            assert actor(BlindView.observe(state.view)) in MOVES
    save(out/"result.json",dict(cases=cases,queries=3*len(cases),max_error=max(r["max_error"] for r in cases),
                                joint=joint.tolist(),independent=solo.tolist(),zero_mass=fallback.tolist(),
                                cold_repeats=actions))


if __name__=="__main__":
    main()
