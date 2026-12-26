"""Identical local and global public inputs for connected and disconnected readouts."""
import numpy as np
try:
    from .common import MOVES
except ImportError:
    from common import MOVES

def public_features(v,old):
    x,y=v.position;board=v.memory;w,h=len(board[0]),len(board)
    def tile(xx,yy):
        return board[yy][xx] if 0<=xx<w and 0<=yy<h else "#"
    sites=[[(j,i) for i,row in enumerate(board) for j,c in enumerate(row) if c==s] for s in "FR"]
    gauges=(v.fuel_distance,v.repair_distance)
    delta=[0 if p is None or d is None else p-d for p,d in zip(old,gauges)]
    known=1-sum(line.count("?") for line in board)/(h*w)
    base=[v.fuel/100,v.health/100,w/45,h/45,x%2,y%2,known,v.last_move is None,
          min(x,w-1-x)/20,min(y,h-1-y)/20,min(abs(v.dx),abs(v.dy))/25,max(abs(v.dx),abs(v.dy))/25]
    rows=[]
    for a,move in enumerate(MOVES):
        dx,dy=move.value;xx,yy=x+dx,y+dy;diag=(a>=4)
        prev=(0,0) if v.last_move is None else v.last_move.value
        local=base+[diag,dx==0,xx%2,yy%2,dx*prev[0]+dy*prev[1],dx==-prev[0] and dy==-prev[1],bool(v.moved)]
        for fwd,side in ((1,0),(2,0),(3,0),(4,0),(1,1),(1,-1),(2,1),(2,-1),(0,1),(0,-1),(-1,0)):
            c=tile(x+dx*fwd-dy*side,y+dy*fwd+dx*side)
            local.extend([c=="#",c=="?",c in "FR"])
        views=[]
        for i,st in enumerate(sites):
            d=gauges[i] if gauges[i] is not None else 90
            detail=[min(d,75)/30,min(max((v.fuel if i==0 else v.health*2)-d,-12),40)/15,delta[i],old[i] is not None]
            # The ordering uses only station positions and distances in the obstacle-free square grid.
            for sx,sy in sorted(st,key=lambda p:(max(abs(p[0]-x),abs(p[1]-y)),abs(p[0]-x)+abs(p[1]-y),p)):
                ax,ay=sx-x,sy-y;cheb=max(abs(ax),abs(ay));man=abs(ax)+abs(ay)
                detail.extend([cheb/25,man/35,(d-cheb)/20,(ax*dx+ay*dy)/25,
                               abs(ax*dy-ay*dx)/25,cheb-max(abs(sx-xx),abs(sy-yy)),
                               (man-abs(sx-xx)-abs(sy-yy))/2])
            views.append(detail)
        assert len(views[0])==len(views[1])==18
        rows.append([local+[i]+views[i]+views[1-i] for i in range(2)])
    return np.asarray(rows,dtype=np.float32).transpose(1,0,2)

def fused(public,edge):
    # Both target heads receive both message fields, own target first.
    return np.concatenate((public,edge,edge[::-1]),axis=-1)
