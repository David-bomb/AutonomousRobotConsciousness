"""Measure geometry-held-out discrimination, calibration, action ranking and direction of errors."""
import json,sys
from collections import defaultdict
import numpy as np
from banks_delay import HERE,DELAYS,save
from train_delay import loadset,get
from value_model import ValueNet,torch
def evaluate(scale,arm,tab):
    model=ValueNet();model.load_state_dict(torch.load(HERE/f'{scale}-{arm}.pt',weights_only=True,map_location='cpu')['state']);dev='cuda' if torch.cuda.is_available() else 'cpu';model.eval().to(dev);ps=[]
    with torch.inference_mode():
        for i in range(0,len(tab['y']),1024):
            x,_=get(tab,slice(i,i+1024),dev);out=model(*x).sigmoid().cpu().numpy();ps.append(out)
    probs=np.concatenate(ps);leg=tab['a'][:,:,0]>100;m=tab['m'];truth=((tab['y'][:,:,None]>>np.arange(11))&1).astype(bool);pos=truth.any(1);neg=(~truth&leg[:,:,None]).any(1);diff=pos&neg
    lead=probs[:,:,0] if arm=='dense' else probs.mean(2);mix=.55*lead+.45*probs.mean(2);a=np.where(leg,mix,-3).argmax(1);ix=np.arange(len(leg));warm=m[:,10]+m[:,11]>0;high=m[:,2]-m[:,4]>8;bid=m[:,8];orig=truth[ix,bid,0];ret={}
    for name,rows in [('all',np.ones(len(ix),bool)),('early-wide',~warm&high),('early-narrow',~warm&~high),('after-service',warm),('H4',tab['tier']==4),('logged-critical',m[:,13]>0)]:
        if not rows.any():continue
        item=dict(rows=int(rows.sum()),geometries=int(np.unique(tab['geo'][rows]).size));results=[]
        for j in (0,2,5,7,10):
            threshold=probs[:,:,j] if arm=='dense' else lead;hit=(threshold>=.5)==truth[:,:,j];select=rows[:,None]&leg;where=rows&diff[:,j];choices=np.where(leg,threshold,-2).argmax(1)
            results.append(dict(k=DELAYS[j],actions=int(select.sum()),accuracy=float(hit[select].mean()),brier=float(((threshold-truth[:,:,j])**2)[select].mean()),mixed_states=int(where.sum()),top_on_mixed=float(truth[ix,choices,j][where].mean()) if where.any() else None))
        where=rows&diff[:,0];can=rows&pos[:,0]&~orig;previous=rows&orig
        area=truth.sum(2);vari=(np.where(leg,area,-1).max(1)!=np.where(leg,area,12).min(1));rs=rows&vari
        item.update(by_delay=results,mixed_k0=int(where.sum()),selected_legal_viable_on_mixed=int(truth[ix,a,0][where].sum()),base_bad_but_recoverable=int(can.sum()),selected_viable_on_base_bad=int(truth[ix,a,0][can].sum()),base_viable=int(previous.sum()),selected_kills_viable=int((~truth[ix,a,0][previous]).sum()),different_margin=int(rs.sum()),average_margin_regret=float((area.max(1)-area[ix,a])[rs].mean()) if rs.any() else None);ret[name]=item
    return ret
def main():
    torch.set_num_threads(1);out={}
    for group,files in [('new800',sorted((HERE/'encoded').glob('valid-*.npz'))),('logged399',sorted((HERE/'encoded').glob('w9-*.npz'))[15:])]:
        tab,n=loadset(files);out[group]={'geometries':n,'rows':len(tab['y']),'models':{}}
        for scale in ('small','large'):
            for arm in ('zero','dense'):out[group]['models'][scale+'-'+arm]=evaluate(scale,arm,tab)
    save(HERE/'prediction.json',out)
if __name__=='__main__':main()
