"""Gate a learned route by short rules fitted to paired positive and negative terminal effects."""
if __package__:
    from .public_runtime import np,MOVES
    from .option_actor import ACTORS,prediction
    from .route_policy import action as propose,board
    from .route_guard import novelty
    from .front import boundary
else:
    from public_runtime import np,MOVES
    from option_actor import ACTORS,prediction
    from route_policy import action as propose,board
    from route_guard import novelty
    from front import boundary

NAMES=('fuel_slack','health_slack','fuel','health','distance_F','distance_R','goal_l1','goal_chebyshev','unknown_fraction','new_information','base_information','reverse','base_reverse','teacher_viable_gain','teacher_short_gain','teacher_goal_gain','base_teacher_viable','base_teacher_short','alternative_teacher_viable','hybrid_gain','goal_axis_gain','frontier_mass_gain','optimistic_finish','station_margin','known_F_extra','known_R_extra','posterior_fit')
def values(v,h,b,a):
    sf=v.fuel-v.fuel_distance;sr=2*v.health-1-v.repair_distance;dx,dy=MOVES[a].value;bx,by=MOVES[b].value;back=tuple(-i for i in v.last_move.value) if v.moved else (0,0)
    t=prediction(v,h,b,'teacher-head.pt');q=prediction(v,h,b,'hybrid-head.pt');f=boundary(v);x,info,_=board(v,h)
    return np.array([sf,sr,v.fuel,v.health,v.fuel_distance,v.repair_distance,abs(v.dx)+abs(v.dy),max(abs(v.dx),abs(v.dy)),sum(s.count('?') for s in v.memory)/(len(v.memory)*len(v.memory[0])),
        novelty(v,a)-novelty(v,b),novelty(v,b),int((dx,dy)==back),int((bx,by)==back),*(t[a]-t[b]),t[b,0],t[b,1],t[a,0],q[a,0]-q[b,0],(dx-bx)*np.sign(v.dx)+(dy-by)*np.sign(v.dy),f[a,5]-f[b,5],info[3]-min(v.fuel,2*v.health-1),min(sf,sr),min(100,info[0]-v.fuel_distance),min(100,info[1]-v.repair_distance),info[5]],np.float32)

def action(v,h,b,c):
    a=propose(v,h,b,ACTORS[c['head']]);
    if a==b:return b
    z=values(v,h,b,a)
    return a if any(all(z[i]<=bound if left else z[i]>bound for i,bound,left in rule) for rule in c['rules']) else b
