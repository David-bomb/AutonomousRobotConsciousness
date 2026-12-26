"""Proof of all startup donors. Restore PPO fam4 only for the two registered streams."""
import sources112 as s
from sources112 import *
import ppo112
CODE=[Path(__file__),Path(ppo112.__file__)]
def ppo_files(arm):return [*parent_files(ppo112.PPO,arm,'fam4'),ppo112.PPO/arm/'done.json',ppo112.PPO/'verified.json']
def cross_check(expected,actual):
    require(set(expected)<=set(actual),'unresolved origin '+repr(set(expected)-set(actual)))
def all_names(folder):
    ids,config=selected(folder)
    return {a:cfg[0]['origin'] for a,cfg in config.items()}
def validate():
    phases={}
    for folder in (HEAD,FIRST,SIB):
        origins=all_names(folder)
        available={'grpo','scratch'}
        if folder==FIRST:available.update(('sarsa','distance24','ppo'))
        cross_check(origins.values(),available)
        phases[phase(folder)]=origins
    allppo={a for r in phases.values() for a,v in r.items() if v=='ppo'}
    require(allppo=={'grpo-g32-ppo-s95002','llds-g32-ppo-s95002'},'PPO firms')
    require(read(X/'resolved.json')['origins']['ppo']==['results/E-0101/ppo-families/b004/weights.pt'],'PPO budget')
    require(ppo112.TAGS[-1]=='fam4','PPO end')
    try:cross_check(phases['first'].values(),{'grpo','sarsa','scratch','distance24'})
    except ValueError as exc:require('ppo' in str(exc),'wrong fault')
    else:raise ValueError('missing PPO accepted')
    proof=X/'checks'/('launch-'+digest(Path(__file__))[:10]+'.json')
    save(proof,dict(inputs=phases,verified_rejection='ppo',donors=sorted(allppo),ppo=digest(ppo112.PPO/'registration.json')))
    return proof
original_inputs=s.inputs
original_payload=s.payload
def full_inputs(folder,arm):
    return original_inputs(folder,arm)+(ppo_files(arm) if folder==FIRST else [])
def full_payload(folder,arm):
    maps,donors,labels,detail=original_payload(folder,arm)
    if folder==FIRST:
        key,st=early_source(arm,'fam4',ppo112.PPO)
        end=read(ppo112.PPO/arm/'done.json')
        require(end==read(ppo112.PPO/'verified.json') and end['semantic']==key,'full paired PPO final')
        donors['ppo']=key,st['net']
        detail['parents']['ppo']=[key,initial_weights(st['net'])]
    return maps,donors,labels,detail
def launch(folder,mode):
    proof=validate()
    if mode=='check':
        print(name(proof));return
    s.RETRY_CODE=[*s.RETRY_CODE,*CODE,proof]
    with patch.object(s,'inputs',full_inputs),patch.object(s,'payload',full_payload):
        if mode=='run':s.register(folder);run_pair(Path(__file__),folder,[phase(folder)])
        else:s.work(folder,mode)
if __name__=='__main__':launch({'head':HEAD,'first':FIRST,'siblings':SIB}[sys.argv[1]],sys.argv[2])
