"""Проверка отрицаний направления по сохранённым полнокартным меткам исключительно train."""
from pathlib import Path
import json,numpy as np
from collections import Counter
HERE=Path(__file__).resolve().parent
ctr=Counter();witness=[];lattice_witness=[]
for path in sorted((HERE/'causal1').glob('*.npz')):
    with np.load(path) as a:
        if 'sign' not in a:continue
        x,legal,signs=a['x'],a['legal'],a['sign'];raw=np.load(HERE/'fork_geometry'/(path.stem+'.npy'))[:,:,44:92].reshape(-1,8,2,2,2,6)
        possible=((raw[:,:,:,:,:,0]>.5)|(raw[:,:,:,:,:,1]>.5)).any(4)
        for i in range(len(x)):
            selected=np.where(legal[i])[0][0]; dist=x[i,selected,:2]*40
            for k in (0,1):
                if dist[k]<.5 or dist[k]>65.4:continue
                down=legal[i]&(signs[i,:,k]==0); assert down.any()
                for mode,label in ((0,'open'),(1,'lattice')):
                    ok=possible[i,:,k,mode]&legal[i];ctr[label+'_observations']+=1;ctr[label+'_true_down']+=int(down.sum());ctr[label+'_excluded_true']+=int((down&~ok).sum());ctr[label+'_excluded_edges']+=int((legal[i]&~ok).sum());ctr[label+'_unique']+=int(ok.sum()==1)
                    if (down&~ok).any():
                        entry=dict(name=path.stem,event=int(i),step=int(a['meta'][i,0]),service='FR'[k],excluded_down=np.where(down&~ok)[0].tolist())
                        (witness if mode==0 else lattice_witness).append(entry)
print(dict(ctr),'open counterexamples',len(witness),'lattice counterexamples',len(lattice_witness)); (HERE/'geometry-audit.json').write_text(json.dumps({'counts':ctr,'open_counterexamples':witness,'lattice_counterexamples':lattice_witness},indent=2),encoding='utf8')
