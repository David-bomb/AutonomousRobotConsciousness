"""Observation-only descriptors of an alternative relative to the wave9 proposal."""
if __package__:
    from .sources import np,MOVES,destination
else:
    from sources import np,MOVES,destination

def describe(v,pair,qs,a):
    votes=[int(q.argmax()) for q in qs]
    b=votes[0];x,y=v.position;dx,dy=MOVES[a].value;bx,by=MOVES[b].value
    legal=[destination(v.window,(1,1),m) is not None for m in MOVES]
    keys=[];values=[]
    def add(k,z):
        keys.append(k);values.append(float(z))
    f,r=v.fuel_distance,v.repair_distance
    fh=2*v.health-v.fuel
    slackf=v.fuel-f;slackr=2*v.health-1-r
    for k,z in (("stock-sign",fh),("stock-absolute",abs(fh)),("fuel",v.fuel),("wear",v.health),
                ("fuel-distance",f),("repair-distance",r),("distance-difference",f-r),
                ("fuel-slack",slackf),("repair-slack",slackr),("slack-gap",slackr-slackf),
                ("min-slack",min(slackf,slackr)),("stock-to-F-via-R",v.fuel-r),
                ("stock-to-R-via-F",2*v.health-1-f),("stock-times-distance-sign",np.sign(fh)*(r-f))):
        add(k,z)
    for k,z in (("opening",votes[1]==a),("margin",votes[2]==a),("majority",votes[1]==votes[2]==a),
                ("three-way",len(set(votes))==3),("first-view",v.last_move is None),
                ("degree",sum(legal)),("diagonal",abs(dx)+abs(dy)-1),("direction-agreement",dx*bx+dy*by),
                ("goal-gain",max(abs(v.dx-bx),abs(v.dy-by))-max(abs(v.dx-dx),abs(v.dy-dy)))):
        add(k,z)
    for k,dist,old in zip(("F","R"),(f,r),pair):
        add(k+"-gradient",0 if old is None else old-dist)
    known=sum(len(line)-line.count("?") for line in v.memory)
    add("known",known);add("known-open",sum(sum(c in ".B" for c in q) for q in v.memory))
    forward=v.last_move.value if v.last_move is not None else (0,0)
    for k,(u,w) in (("alternative",(dx,dy)),("reference",(bx,by))):
        add(k+"-last",u*forward[0]+w*forward[1])
        add(k+"-unknown",sum(int(v.memory[j][i]=="?") for j in range(max(0,y+w-1),min(len(v.memory),y+w+2))
                             for i in range(max(0,x+u-1),min(len(v.memory[0]),x+u+2))))
    for i,q in enumerate(qs):
        vq=q[legal]
        gap=float(q[a]-q[b])
        add(f"source-{i}-gap",np.clip(gap/max(.25,float(vq.std())),-6,6))
        gap=float(vq.max()-np.partition(vq,-2)[-2]) if len(vq)>1 else 0
        add(f"source-{i}-conviction",min(6,gap/max(.25,float(vq.std()))))
    for symbol,dist in (("F",f),("R",r)):
        stations=sorted((max(abs(i-x),abs(j-y)),i-x,j-y) for j,line in enumerate(v.memory)
                        for i,c in enumerate(line) if c==symbol)
        for i,(cheb,sx,sy) in enumerate(stations):
            key=f"{symbol}{i}"
            gain=max(abs(sx-bx),abs(sy-by))-max(abs(sx-dx),abs(sy-dy))
            add(key+"-distance",cheb);add(key+"-detour",dist-cheb)
            add(key+"-gain",gain);add(key+"-stock-gain",gain*np.sign(fh))
    return keys,values
