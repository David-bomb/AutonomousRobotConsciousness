from common import HERE,RUN,read,write,sha
from controller import CONFIG

def main():
    sr=read(HERE/'pick-summary.json');order=list(dict.fromkeys(['safe-01','safe-rank-01','joint-0','simple-0',*CONFIG]));groups={
        'walk-proof':[m for m in CONFIG if CONFIG[m][0]=='walk' and CONFIG[m][2] is None],
        'walk-rank':[m for m in CONFIG if CONFIG[m][0]=='walk' and CONFIG[m][2] is not None],
        'simple':[m for m in CONFIG if CONFIG[m][0]=='simple'],
        'joint-proof':[m for m in CONFIG if CONFIG[m][0]=='joint' and CONFIG[m][2] is None],
        'safe':[m for m in CONFIG if CONFIG[m][0]=='safe'],
        'joint-rank':[m for m in CONFIG if CONFIG[m][0]=='joint' and CONFIG[m][2] is not None],
        'terminal':[m for m in CONFIG if CONFIG[m][0]=='terminal']}
    def key(m):
        z=sr['modes'][m];return (-z['outcomes'].get('SUCCESS',0),len(sr['pairs']['wave9/'+m]['losses']),len(z['changes']),order.index(m))
    choices={k:min(v,key=key) for k,v in groups.items()};winner=min((v for k,v in choices.items() if not k.startswith('walk')),key=key)
    modes=list(dict.fromkeys(['wave9',winner,*choices.values(),'walk-0','simple-0','joint-0','safe-01']))
    files=['controller.py','common.py','search.py','features.py','ranking.py','weights.json','joint.dll','geodesics.cpp','banks.json','pick.jsonl','hold-1.jsonl','hold-2.jsonl','selection-plan.md','pick-lock.json']
    parents=['wave9/seal.json','wave9/first_combined.py','wave9/selection.json','origin/arrival-arbitration/sources.py','survey/fuel_walks.dll','survey/fuel_walks.cpp','survey/fuel_gate.py']
    assert sha(RUN/'wave9/seal.json')=='a9c29a3bdb3400cc32ac7267cbd421f6cb83b9dcf58ad8265f20d28a8f6053ca'
    write(HERE/'freeze.json',dict(winner=winner,families=choices,qualified=modes,rank={m:key(m) for m in CONFIG},
        files={k:sha(HERE/k) for k in files},parents={k:sha(RUN/k) for k in parents},api='load().scores(view, previous=None); eight scores in tuple(Move) order, first maximum',
        limit='period=2, natural stock and public snapshots with at most the previous real pair of F/R readings'))
    print('freeze',winner,choices,sha(HERE/'freeze.json'),flush=True)
if __name__=='__main__':main()
