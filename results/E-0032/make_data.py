"""Z01d stores train targets separately from the visible board."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from scipy import ndimage

from common import J01,BlindView,MOVES,Status,bank,environment,np,output,sha,torch,write
from maze.grid import destination,locations,wave
from policy_impl import board


def fields(level):
    h,w=len(level.grid),len(level.grid[0])
    groups=[[level.goal],locations(level.grid,"F"),locations(level.grid,"R")]
    lengths=np.full((3,h,w),-1,np.int16)
    targets=np.zeros((3,h,w),np.uint8)
    legal=np.zeros((h,w),np.uint8)
    for k,sites in enumerate(groups):
        for (x,y),dist,_ in wave(level.grid,sites):
            lengths[k,y,x]=dist
    for y,row in enumerate(level.grid):
        for x,c in enumerate(row):
            if c=="#":continue
            for i,move in enumerate(MOVES):
                pos=destination(level.grid,(x,y),move)
                if pos is None:continue
                xx,yy=pos;legal[y,x]|=1<<i
                for k in range(3):
                    if lengths[k,y,x]>0 and lengths[k,yy,xx]==lengths[k,y,x]-1:
                        targets[k,y,x]|=1<<i
    return lengths,targets,legal


def collect(job):
    out,i,row,trip=job
    torch.set_num_threads(1)
    env=environment(row)
    lengths,targets,legal=fields(env.level)
    schedule=set(np.linspace(0,min(159,len(trip["moves"])-1),num=min(8,len(trip["moves"])),dtype=int))
    boards=[];masks=[];centers=[]
    for a in trip["moves"]:
        if env.steps in schedule:
            v=BlindView.observe(env.view)
            x,y=v.position
            b=board(v.memory,(x+v.dx,y+v.dy))
            unknown=b==1
            open_road=b>=3
            # Every legal diagonal connects vertices already connected by two axial moves.
            components,_=ndimage.label(open_road)
            covered=ndimage.convolve(unknown.astype(np.int16),np.ones((3,3),np.int16),mode="constant")==0
            valid=(components==components[y,x])&covered&open_road
            if not valid[y,x] or (targets & np.bitwise_not(legal)[None]).any():
                raise ValueError("invalid physical target")
            boards.append(b);masks.append(valid);centers.append((x,y))
        env.step(MOVES[int(a)])
    if env.status.name!=trip["status"] or env.steps!=trip["steps"]:
        raise ValueError("J01t replay differs")
    np.savez_compressed(out/f"case-{i:04}.npz",boards=np.stack(boards),mask=np.stack(masks),
        readings=lengths[1:],labels=targets,legal=legal,real=np.asarray(centers,np.int16))
    return len(boards),sum(int(m.sum()) for m in masks)


def main():
    out=output("Z01d")
    pool={r["name"]:r for r in bank("train")}
    shards=sorted(J01.glob("shard-*.json"))
    digest=hashlib.sha256(b"".join(bytes.fromhex(sha(p)) for p in shards)).hexdigest()
    if digest!="fef6f091899a50a4fc49564afeaf6ce868e0c053d59d4bc41a0a9a0e5fc431a3":
        raise ValueError("J01t digest changed")
    trips=[r for p in shards for r in json.loads(p.read_bytes())]
    held=set()
    for f in sorted({r["family"] for r in trips}):
        rows=[r["name"] for r in trips if r["family"]==f]
        rows.sort(key=lambda s:hashlib.sha256(("32001/"+s).encode()).hexdigest())
        held.update(rows[:10])
    write(out/"split.json",dict(cases=[r["name"] for r in trips],held=sorted(held),source=digest))
    jobs=[(out,i,pool[r["name"]],r) for i,r in enumerate(trips)]
    with ProcessPoolExecutor(max_workers=4) as executor:
        counts=list(executor.map(collect,jobs,chunksize=4))
    write(out/"ready.json",dict(maps=len(trips),held=len(held),snapshots=sum(n for n,_ in counts),
        positions=sum(p for _,p in counts)))


if __name__=="__main__":
    main()

