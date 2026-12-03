if __package__:
    from .common import MOVES,np,HERE
else:
    from common import MOVES,np,HERE
from functools import lru_cache

def action_features(v,pair,q,sample):
    legal,out,info=sample;w=len(v.memory[0]);h=len(v.memory);x,y=v.position;sites={kind:[(i%w,i//w) for i,c in enumerate(''.join(v.memory)) if c==kind] for kind in 'FR'};C=[]
    q=q.copy();q[~legal]=q[legal].min();scaled=np.clip((q-q[legal].max())/max(.04,np.std(q[legal])),-5,0);raw=np.clip(q-q[legal].max(),-8,0)/4
    post=out.transpose(1,0,2).reshape(8,-1);post=np.concatenate([post,post-post[legal].mean(0),post-post[legal].max(0)],axis=1)
    last=v.last_move.value if v.last_move and v.moved else (0,0);global_values=[v.fuel/50,v.health/40,v.fuel_distance/40,v.repair_distance/40,np.clip((v.fuel-v.fuel_distance)/10,-3,3),np.clip((2*v.health-1-v.repair_distance)/12,-3,3),np.clip((v.health-v.repair_distance)/10,-3,3),*(0 if a is None else max(-1,min(1,b-a)) for a,b in zip(pair,[v.fuel_distance,v.repair_distance])),np.log1p(info[2])/4,info[1]/8,*(np.log1p(info[3:6])/4),*info[8:12],info[6]/24,info[7],sum(row.count('?') for row in v.memory)/(w*h),int(legal.sum())/5,w/32,h/32]
    for a,m in enumerate(MOVES):
        dx,dy=m.value;xx=x+dx;yy=y+dy;new=sum(0<=yy+j<h and 0<=xx+i<w and v.memory[yy+j][xx+i]=='?' for j in (-1,0,1) for i in (-1,0,1))/5
        geo=[]
        for group in [sites['F'],sites['R'],[(x+v.dx,y+v.dy)]]:
            group=sorted(group,key=lambda s:(abs(s[0]-x)+abs(s[1]-y),max(abs(s[0]-x),abs(s[1]-y))))
            for tx,ty in group:
                md=abs(tx-x)+abs(ty-y);cd=max(abs(tx-x),abs(ty-y));geo.extend([md/35,cd/30,(md-(abs(tx-xx)+abs(ty-yy)))/2,cd-max(abs(tx-xx),abs(ty-yy))]);
        C.append([scaled[a],raw[a],float(a==q.argmax()),new,float(last==(-dx,-dy)),float(last==(dx,dy)),float(dx*dy!=0),*geo,*global_values])
    return np.concatenate([np.asarray(C,dtype='f4'),post.astype('f4')],axis=1)

@lru_cache(3)
def weights(name):
    with np.load(HERE/name) as p:return dict(p)
def infer_head(X,mask,name='head.npz'):
    state=weights(name);x=(X-state['mean'])/state['std'];x=np.clip(x,-5,5);h=np.tanh(x@state['w0']+state['b0']);mean=h[mask].mean(0);h2=np.tanh(h@state['w1']+mean@state['pool']+state['b1']);return h2@state['w2']+state['b2']
