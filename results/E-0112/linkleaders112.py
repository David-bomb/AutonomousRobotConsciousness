"""H-02, H-03. Tie the signed ten paired points to the next independent branch. No policy calls."""
from scope112 import *
import bridge112 as store
HERE=Path(__file__)
PROOF=X/'checks/leaders-10/verified.json'
AREA=X/'checks/owner-pause-20261219'
ROOT=X/'supply/leaders'
OUT=X/'checks/leaders-11'/digest(HERE)[:10]
def main():
    store.torch.set_num_threads(1)
    require(digest(PROOF)=='d3a5858d76f735c7d998a0a0c27d5b3788850bd3a69af50e6a1728e56616d787','input proof')
    p=read(PROOF)
    require(digest(AREA/'manifest.json')==p['copy'] and digest(ROOT/'registration.json')==p['source'],'source and copy')
    book=read(ROOT/'registration.json')
    require(all(digest(D/n)==h for n,h in book['source'].items()),'registered files')
    files=read(AREA/'manifest.json')['files']
    for name_,item in files.items():
        other=ROOT/name_ if name_!='STOP' else AREA/'original.marker'
        require(digest(other)==digest(AREA/'snapshot'/name_)==item['sha256'],name_)
    spec=book['spec'];prior=spec['order'][:6]
    stand=spec['order'][6];tag=p['next'];config=spec['active'][stand][0]
    require(prior==p['closed'] and stand+'-'+str(config['budget'])==tag and
        config['seed']==95003 and config['origin']=='family28' and config['budget']==65536,'order')
    require(len(p['all'])==10 and len(files)==158,'checkpoint inventory')
    pairs={}
    for arm in 'AB':
        for k,part in p['all'].items():
            require(read(ROOT/'sync'/arm/(k+'.json'))==part['confirmed'],'receipt '+k)
            commits=list((ROOT/arm/k).glob('gen-*/COMMIT'))
            require(len(commits)==1 and commits[0].relative_to(ROOT).as_posix() in files,'generation '+k)
        contract=ROOT/arm/tag/'contract.json'
        require(contract.relative_to(ROOT).as_posix() in files,'prior contract')
        m,st,tape,details=store.fetch(ROOT,arm,tag,'groups',config['budget'])
        t=m['identity']
        require(t==read(contract) and t['config']==config and t['branch']==tag and t['registration']==p['source'] and
                t['parent']==spec['start']['key'] and t['prefix']==sha(b'') and t['parent']!=p['latest']['confirmed']['key'],'independent parent')
        rows=list(map(json.loads,tape.splitlines()))
        require(len(rows)==m['end']['groups'] and rows[-2]['commands']<config['budget']<=rows[-1]['commands']==m['end']['commands'] and
                rows[-1]['updates']==m['end']['updates']==sum(r['applied']for r in rows) and not rows[-1]['pending'],'budget')
        pairs[arm]=dict(contract=digest(contract),origin=t['parent'],confirmed=store.receipt(m),data=sha(tape),
            steps=m['end'],state=store.fingerprint(st),mixed=sum(r['varying']for r in rows),rides=sum(len(r['rides'])for r in rows))
    require(pairs['A']==pairs['B'],'compare')
    z=pairs['A']
    check=dict(prior=digest(PROOF),registration=p['source'],dependency=digest(HERE),inventory=len(files),unchanged=10,
               newly_verified=tag,seed=config['seed'],paired=z,scope='Six earlier branches byte-identical, new independent input. Configuration and registered parent checked. No new rollouts in this check.')
    file=OUT/'verified.json'
    save(file,check)
    print(name(file),z['steps'],z['mixed'],z['rides'],z['confirmed']['key'])
if __name__=='__main__':main()
