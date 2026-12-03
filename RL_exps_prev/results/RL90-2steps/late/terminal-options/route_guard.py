"""Empirical action guards that protect incumbent exploration and suppress local reversals."""
if __package__:
    from .public_runtime import MOVES
    from .route_policy import action as propose
    from .option_actor import ACTORS,prediction
else:
    from public_runtime import MOVES
    from route_policy import action as propose
    from option_actor import ACTORS,prediction

MENU={}
for n,head,back,protect,agree,margin,threshold in [
    ('keep','actor-mixed',1,1,0,15,.18),('vote','actor-mixed',1,1,1,15,.18),('hard','actor-hybridwide',1,1,0,15,.24),
    ('front','actor-mixed',0,1,0,8,.24),('explore','actor-mixed',1,2,0,15,.18),('budget','actor-mixed',1,1,0,0,.30),
    ('confident','actor-firm',1,1,1,6,.40),('negative','actor-hybridwide',1,1,1,-1,.22)]:
    MENU['guard-'+n]=dict(type='guard',head=head,back=back,protect=protect,agree=agree,margin=margin,threshold=threshold)
for n,head,agree,margin,threshold in [('broad','actor-mixed',0,24,.08),('firm','actor-firm',0,16,.33),('hybrid','actor-hybridwide',0,24,.15),
    ('tight','actor-mixed',0,2,.22),('joint','actor-mixed',1,15,.20)]:
    MENU['guard-explore'+n]=dict(type='guard',head=head,back=1,protect=2,agree=agree,margin=margin,threshold=threshold)

def novelty(v,a):
    dx,dy=MOVES[a].value;x=v.position[0]+dx;y=v.position[1]+dy;h=len(v.memory);w=len(v.memory[0]);return sum(v.memory[j][i]=='?' for j in range(max(0,y-1),min(h,y+2)) for i in range(max(0,x-1),min(w,x+2)))

def action(v,h,b,c):
    if min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)>c['margin']:return b
    a=propose(v,h,b,ACTORS[c['head']]);
    if a==b:return b
    if c['back'] and v.last_move is not None and v.moved and tuple(-i for i in v.last_move.value)==MOVES[a].value:return b
    gain=novelty(v,a)-novelty(v,b)
    if c['protect'] and gain<0 or c['protect']==2 and gain<=0:return b
    if c['agree'] and propose(v,h,b,ACTORS['actor-hybridwide' if c['head']!='actor-hybridwide' else 'actor-firm'])!=a:return b
    q=prediction(v,h,b,'teacher-head.pt');return a if max(q[a,0]-q[b,0],q[a,1]-q[b,1])>c['threshold'] else b
