from functools import lru_cache
if __package__:
    from .common import HERE,np
else:
    from common import HERE,np
from maze.grid import wave

@lru_cache(maxsize=2048)
def public_map(mem,point,goal):
    w=len(mem[0]);h=len(mem);sites=[(i%w,i//w) for typ in 'FR' for i,c in enumerate(''.join(mem)) if c==typ]+[goal]
    most=(0,point);even=0;total=0;opens=0
    for y,row in enumerate(mem):
        for x,c in enumerate(row):
            if c!='?':total+=1;opens+=c!='#';even+=int(x%2==0 and y%2==0 and c!='#')
    for (x,y),d,_ in wave(mem,[point]):
        if d>48:break
        if d>most[0] and all(mem[y+j][x+i]!='?' for j in (-1,0,1) for i in (-1,0,1)):most=d,(x,y)
    return sites,most,even,total,opens

def specific_features(v,pair):
    W=len(v.memory[0]);H=len(v.memory);pos=v.position;goal=(pos[0]+v.dx,pos[1]+v.dy);sites,(t,start),even,total,opens=public_map(v.memory,pos,goal)
    fs=v.fuel+t;hs=v.health+t//2;small=min(fs,hs);big=max(fs,hs);f0=fs<=hs;tiers=[i for i,(lo,hi) in enumerate([(9,13),(11,14),(13,17),(15,18)]) if min(W//2,H//2)>=lo and max(W//2,H//2)<=hi];ti=min(tiers or [0]);ta=max(tiers or [3]);M1=[(5,8),(3,6),(2,4),(0,2)];M2=[(7,12),(5,9),(3,6),(1,4)];lo1=small-M1[ti][1];hi1=small-M1[ta][0];minleg=big-hi1-M2[ti][1];maxleg=big-lo1-M2[ta][0]
    def metrics(a,b):
        dx=abs(a[0]-b[0]);dy=abs(a[1]-b[1]);return dx+dy,max(dx,dy),min(dx,dy)
    def normdist(a,b):return [k/30. for k in metrics(a,b)]
    delta=[0 if old is None else new-old for new,old in zip((v.fuel_distance,v.repair_distance),pair)];global_x=[W/32,H/32,total/(W*H),opens/max(1,total),min(even,8)/4,t/20,ti/3,ta/3,fs/60,hs/60,v.fuel/40,v.health/40,v.fuel_distance/30,v.repair_distance/30,*delta,float(f0),lo1/30,hi1/30,minleg/30,maxleg/30,*normdist(start,goal),*normdist(pos,goal),int(v.last_move is None)]
    X=[]
    for i,s in enumerate(sites):
        same=[sites[i^1]] if i<4 else [s];opposite=sites[2:4] if i<2 else sites[:2] if i<4 else sites[:2];opposite=sorted(opposite,key=lambda q:metrics(s,q));remaining=sorted(sites[:4],key=lambda q:metrics(s,q));kind=i//2;d=(v.fuel_distance if i<2 else v.repair_distance) if i<4 else max(abs(v.dx),abs(v.dy));m,cheb,_=metrics(pos,s);om,oc,_=metrics(start,s);last=v.last_move.value if v.last_move else (0,0);prev=(pos[0]-last[0],pos[1]-last[1]);old=pair[kind] if i<4 else None
        local=[float(i<2),float(2<=i<4),float(i==4),float(s[0]%2),float(s[1]%2),min(s[0],W-1-s[0])/16,min(s[1],H-1-s[1])/16,*normdist(pos,s),*normdist(start,s),*normdist(s,goal),*normdist(s,same[0]),*normdist(s,opposite[0]),*normdist(s,opposite[1]),*normdist(start,same[0]),(d-m)/20,(d-cheb)/20,float((d-m)%2),float(cheb<=d),float(m<=d),float(old is not None and metrics(prev,s)[1]>old),float(s[0]%2==0 and s[1]%2==0),float((i<2)==f0), (hi1-om)/20,(hi1-oc)/20,(maxleg-metrics(s,opposite[0])[1])/20,(maxleg-metrics(s,opposite[1])[1])/20]
        X.append([*global_x,*local]);
    return np.array(X,dtype='f4')

@lru_cache(1)
def site_weights():
    with np.load(HERE/'station.npz') as p:return dict(p)
@lru_cache(maxsize=256)
def predict_specific(v,pair):
    p=site_weights();x=np.clip((specific_features(v,pair)-p['mean'])/p['std'],-6,6);a=np.tanh(x@p['a']+p['ab']);h=np.tanh(a@p['b']+a.mean(0)@p['pool']+p['bb']);z=h@p['c']+p['cb'];out=np.zeros_like(z)
    def soft(rows,col):
        q=z[rows,col];q=np.exp(q-q.max());out[rows,col]=q/q.sum()
    for sec in [slice(0,2),slice(2,4)]:soft(sec,0)
    soft(slice(0,4),1);soft(slice(0,4),2);soft(slice(0,5),3);return out
