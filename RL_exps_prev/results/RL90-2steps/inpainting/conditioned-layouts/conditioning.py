import numpy as np
try:
    from .common import MOVES
except ImportError:
    from common import MOVES

def public_vector(v,pair):
    board=np.array([list(s) for s in v.memory]);h,w=board.shape;ygrid,xgrid=np.indices((h,w));x,y=v.position
    known=board!="?";open_=known&(board!="#");ordinary=(board==".")|(board=="#")|(board=="B")
    f,r=v.fuel_distance or 0,v.repair_distance or 0
    feat=[w/40,h/40,min(w,h)/40,max(w,h)/40,f/35,r/35,(f-r)/30,
          (0 if pair[0] is None else pair[0]-f),(0 if pair[1] is None else pair[1]-r),
          v.fuel/100,v.health/100,(2*v.health-v.fuel)/80,x/(w-1),y/(h-1),v.dx/w,v.dy/h,
          x%2,y%2,(ordinary.sum()/50)**.5,v.last_move is None]
    for parity in range(4):
        p=(xgrid%2+2*(ygrid%2)==parity)&ordinary
        feat.extend((np.sum(p&open_)/max(1,p.sum()),min(1,p.sum()/20)))
    for symbol in "FR":
        sy,sx=np.where(board==symbol)
        for xx,yy in sorted(zip(sx,sy),key=lambda v:(max(abs(v[0]-x),abs(v[1]-y)),v)):
            feat.extend((abs(xx-x)/w,abs(yy-y)/h,max(abs(xx-x),abs(yy-y))/35,xx%2,yy%2))
    # Counts of visible 2x2 wall shapes do not require a hidden family label.
    observed=known[:-1,:-1]&known[:-1,1:]&known[1:,:-1]&known[1:,1:]
    code=open_[:-1,:-1].astype(int)+2*open_[:-1,1:]+4*open_[1:,:-1]+8*open_[1:,1:]
    hist=np.bincount(code[observed],minlength=16);feat.extend(hist/max(1,hist.sum()))
    return np.asarray(feat,np.float32)
