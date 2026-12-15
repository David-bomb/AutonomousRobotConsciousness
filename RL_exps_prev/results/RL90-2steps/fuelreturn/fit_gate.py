"""Train the frontier length distribution on separate complete training mazes."""
import argparse,ctypes,json
from itertools import islice
from pathlib import Path
import numpy as np
from runtime import HERE,ROOT,save
from gate_model import features,lib,Gate
import torch
from torch import nn
CUTS=(15,30,45,60,80,100)
def collect(lo,hi,target):
    rng=np.random.default_rng(90761);X=[];Y=[];G=[];names=[];counts=[]
    with (ROOT/'results/E-0016/sequence/spatial/large.jsonl').open(encoding='utf8') as source:
        rows=(json.loads(s) for s in islice(source,lo,hi))
        for i,row in enumerate(rows):
            grid=row['grid'];w=len(grid[0]);h=len(grid)
            truth=''.join(grid).encode();a=truth.index(b'A');goal=truth.index(b'B')
            names.append(row['geometry']);total=0
            for radius,both,chosen in [(int(rng.integers(5,18)),0,0),(int(rng.integers(20,40)),1,0),(int(rng.integers(44,51)),1,0),(int(rng.integers(20,51)),1,1)]:
                memory=ctypes.create_string_buffer(w*h);pos=lib.training_window(truth,w,h,a,chosen,radius,both,memory)
                args=(memory.raw,w,h,pos,goal);x,ids=features(args)
                if not ids.size:continue
                d=np.empty(len(ids),np.int32);lib.training_distances(*args,truth,d)
                X.append(x.astype(np.float32));Y.append(d.astype(np.int16));G.append(np.full(len(d),i,np.int32));total+=len(d)
            counts.append(total)
            if (i+1)%300==0:print('prepared',i+1,sum(counts),flush=True)
    np.savez_compressed(HERE/target,x=np.concatenate(X),length=np.concatenate(Y),group=np.concatenate(G),hashes=names)
def train(path,output):
    torch.set_num_threads(1);torch.manual_seed(9042)
    data=np.load(HERE/path);x=torch.from_numpy(data['x']);d=data['length'];group=data['group']
    y=torch.from_numpy(np.searchsorted(CUTS,d).astype(np.int64))
    train=np.flatnonzero(group%10!=9);valid=np.flatnonzero(group%10==9)
    net=Gate();opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.004)
    best=100.;hist=[];rng=np.random.default_rng(7162)
    for epoch in range(24):
        net.train();rng.shuffle(train)
        for batch in np.array_split(train,max(1,len(train)//480)):
            z=net(x[batch]);loss=nn.functional.cross_entropy(z,y[batch]);opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            net.eval();z=net(x[valid]);loss=float(nn.functional.cross_entropy(z,y[valid]))
            prob=z.softmax(1).cumsum(1);binary=(d[valid]<=60).astype(float)
            stats=dict(epoch=epoch,loss=loss,brier60=float(np.mean((prob[:,3].numpy()-binary)**2)),actual60=float(binary.mean()))
            hist.append(stats)
            if loss<best:best=loss;torch.save(net.state_dict(),HERE/output)
    save(HERE/'gate-train.json',dict(source='spatial/large.jsonl rows 1100:2900',geometries=len(data['hashes']),train_rows=len(train),valid_rows=len(valid),epochs=hist))
    print('rows',len(train),len(valid),'best validation loss',best)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--rows',type=int,default=1800);ap.add_argument('--prepared',action='store_true')
    a=ap.parse_args();name='gate-data.npz'
    if not a.prepared:collect(1100,1100+a.rows,name)
    train(name,'gate.pt')
