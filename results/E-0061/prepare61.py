"""H01: decode only registered rows; replay, then label addresses from the actual suffix."""
from collections import Counter
import multiprocessing as mp
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
from actor61 import BlindView, MOVES, Geometry, SITE_DIM, ACT_DIM, np
from common61 import HERE, RUNS, TRACKS, Status, allowed_bank, begin, env_for, panel_names, select, setup, sha, record, write


def alternatives(geometry,delta,visited):
    dx,dy=delta; g=geometry
    target=(g.x+dx,g.y+dy)
    known=g.unknown[target[1]*g.w+target[0]]
    out=[]
    for a,b in sorted({(sx*i,sy*j) for i,j in ((dx,dy),(dy,dx)) for sx in (-1,1) for sy in (-1,1)}):
        cell=(g.x+a,g.y+b)
        if cell in visited or cell==target:continue
        x,y=cell
        if not (0<=x<g.w and 0<=y<g.h):continue
        address=y*g.w+x
        if g.cells[address]!=ord("#") and g.unknown[address]==known:out.append(address)
    return out


def build(job):
    ix,source,source_index,role,row,raw=job
    rng=np.random.default_rng([61002,ix])
    env=env_for(row)
    track=[env.position];views=[]
    moves=raw["moves"]
    for t,letter in enumerate(moves):
        if env.status is not Status.RUNNING:raise ValueError("commands after terminal")
        if t%4==0:views.append(BlindView.observe(env.view))
        env.step(MOVES[int(letter)])
        track.append(env.position)
    for field,val in (("status",env.status.name),("steps",env.steps),("refuels",env.refuels),("repairs",env.repairs)):
        if field in raw and raw[field]!=val:raise ValueError((row["name"],field))
    assert env.status is not Status.RUNNING and (source!="witness" or env.status is Status.SUCCESS)
    acts=[];sites=[];bias=[];legal=[];site_offsets=[0];labels=[];actions=[]
    query=[];pairs=[];skips=Counter()
    for i,view in enumerate(views):
        t=i*4
        g=Geometry(view)
        addresses,feat,ctx,prior,mask=g.public()
        site_offsets.append(site_offsets[-1]+len(addresses))
        acts.append(feat.astype(np.float16));sites.append(ctx.astype(np.float16));bias.append(prior.astype(np.float16));legal.append(mask)
        action=int(moves[t]);assert mask[action]
        actions.append(action)
        pub={int(a):k for k,a in enumerate(addresses)}
        follow=-1
        if env.status is Status.SUCCESS:
            for x,y in track[t+1:]:
                if y*g.w+x in pub:
                    follow=pub[y*g.w+x];break
            assert follow>=0
        labels.append(follow)
        for h in (4,12,32):
            end=min(t+h,env.steps);x,y=track[end]
            dx,dy=x-view.position[0],y-view.position[1]
            radius=max(abs(dx),abs(dy))
            if radius==0:
                skips[f"h{h}_zero"]+=1;continue
            alt=alternatives(g,(dx,dy),set(track[t+1:end+1]))
            if not alt:
                skips[f"h{h}_unmatched"]+=1;continue
            a1=y*g.w+x
            a2=int(rng.choice(alt))
            query.append(g.query([a1,a2]).astype(np.float16))
            def kind(z):
                return 1 if z==g.goal else {ord("F"):2,ord("R"):3}.get(int(g.cells[z]),0)
            def goal_radius(z):
                return max(abs(z%g.w-g.goal%g.w),abs(z//g.w-g.goal//g.w))
            pairs.append([i,h,end-t,radius,a1,a2,kind(a1),kind(a2),int(end==env.steps),
                          goal_radius(a1),goal_radius(a2),g.x,g.y,g.w])
    file=RUNS/"H01"/f"ep-{ix:05d}.npz"
    np.savez_compressed(file,act=np.concatenate(acts),sites=np.concatenate(sites),bias=np.concatenate(bias),
        legal=np.stack(legal),offsets=np.asarray(site_offsets),follow=np.asarray(labels,np.int32),
        actions=np.asarray(actions,np.uint8),q=np.asarray(query,np.float16).reshape(-1,2,8,ACT_DIM),
        pairs=np.asarray(pairs,np.int32).reshape(-1,14))
    return dict(name=row["name"],family=row["family"],role=role,source=source,source_row=source_index,
       file=file.name,sha256=sha(file),steps=env.steps,status=env.status.name,states=len(views),pairs=len(pairs),
       skips=skips,refuels=env.refuels,repairs=env.repairs,moves=moves)


def main():
    out=begin("H01",{HERE/"prepare61.py",HERE/"common61.py"})
    roles=panel_names();by_name={n:k for k,ls in roles.items() for n in ls}
    rows={r["name"]:r for r in allowed_bank("panel")}
    jobs=[]
    for source,path in TRACKS.items():
        names=set(by_name) if source=="witness" else set(roles["fit"])
        for src,entry in select(path,names):
            n=entry["name"]
            jobs.append((len(jobs),source,src,by_name[n],rows[n],
                         {k:entry[k] for k in ("moves","status","steps","refuels","repairs") if k in entry}))
    write(out/"panel.json",roles)
    with mp.get_context("spawn").Pool(3,initializer=setup) as pool:
        for count,rec in enumerate(pool.imap_unordered(build,jobs,chunksize=1),1):
            record(out/"index.jsonl",rec)
            if count%200==0:print("H01",count,len(jobs),flush=True)
    write(out/"ready.json",dict(episodes=len(jobs),index=sha(out/"index.jsonl"),panel=sha(out/"panel.json")))


if __name__=="__main__":main()
