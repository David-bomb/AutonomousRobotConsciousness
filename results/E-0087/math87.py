import numpy as np
import torch
from common87 import HERE,output,write,read
from policy_impl import BlindView, MOVES, FieldNet, opening_fields, legal_moves, pad, Policy


def view_for(grid,p,b):
    x,y=p
    window=tuple("".join(grid[j][i] if 0<=j<len(grid) and 0<=i<len(grid[0]) else "#"
                         for i in range(x-1,x+2)) for j in range(y-1,y+2))
    return BlindView(tuple(grid),window,(x,y),b[0]-x,b[1]-y,None,None,None,None)


def main():
    out=output("F87-M")
    bank=read(HERE/"verifier/V87-GRAPH.json")
    total=0
    for case in [*bank["cases"],bank["ABF"],bank["AB_dotF"]]:
        grid,p,b=(case[k] for k in ("grid","position","B"))
        v=view_for(grid,p,b)
        h,w=len(grid),len(grid[0])
        board=np.frombuffer("".join(grid).encode(),np.uint8).reshape(h,w)
        field=opening_fields(board,p[1]*w+p[0],b[1]*w+b[0],legal_moves(v),False)
        bits=(field*(1<<np.arange(8)[:,None,None])).sum(0).ravel()
        assert list(bits)==case["action_bits"],case
        total+=len(bits)
    torch.manual_seed(87002)
    net=FieldNet().eval()
    torch.nn.init.normal_(net.output.weight,std=.03)
    actor=Policy(net)
    cases=[view_for((".....",".##..","....."),(2,2),(4,0)),
           view_for(("........",)*8,(1,1),(6,3))]
    inputs=[actor.inputs(v) for v in cases]
    x,leg,weights=zip(*inputs)
    def forward(n):
        xx=pad(x[:n],"cpu")
        valid=pad([np.ones(a.shape[1:],bool) for a in x[:n]],"cpu")
        ll=torch.from_numpy(np.stack(leg[:n]))
        return net(xx,valid,ll),net.physical(xx,valid,ll,pad(weights[:n],"cpu"))
    with torch.no_grad():
        a,ap=forward(1)
        b,bp=forward(2)
        err=float((a[0]-b[0,:,:a.shape[2],:a.shape[3]]).abs().max())
        assert err<=1e-5 and ap[0].argmax()==bp[0].argmax() and np.array_equal(leg[0],legal_moves(cases[0]))
        assert weights[0].sum()==1
        isolated=view_for((".#.",),(0,0),(2,0))
        assert not legal_moves(isolated).any() and actor(isolated)==MOVES[0]
    write(out/"result.json",dict(graphs=len(bank["cases"]),destinations=total,padding_error=err,
            physical_error=float((ap[0]-bp[0]).abs().max()),padding_action=int(ap[0].argmax()),no_station=True,no_exit=True))


if __name__=="__main__":
    main()
