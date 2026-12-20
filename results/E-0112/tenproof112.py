"""Verify the model-bearing subset of the first ten checkpoints and their eleventh independent boundary."""
from scope112 import *
import bridge112 as b
HOME=X/'checks/leaders-10'
OUT=HOME/digest(Path(__file__))[:10]
BASE=HOME/'evidence'
LIVE=X/'supply/leaders'
FIRST=HOME/'verified.json';NEXT=X/'checks/leaders-11/56d3004c03/verified.json'
def run():
    b.torch.set_num_threads(1)
    require(digest(FIRST)=='d3a5858d76f735c7d998a0a0c27d5b3788850bd3a69af50e6a1728e56616d787' and
            digest(NEXT)=='22a42dcfdb7e763eedd8f9b0d8d7f1a349c4ce987476963dd790cf9e066e953b','historical receipts')
    a,c=read(FIRST),read(NEXT)
    require(c['prior']==digest(FIRST) and c['registration']==a['source']==digest(LIVE/'registration.json'),'registration')
    require(digest(BASE/'manifest.json')==a['copy'] and digest(BASE/'checks/0362e0c589/verified.json')==digest(FIRST),'manifest')
    require(digest(X/'paused112.py')==a['code'] and digest(X/'linkleaders112.py')==c['dependency'],'source signatures')
    subset={n:info for n,info in read(BASE/'manifest.json')['files'].items()if n!='STOP'}
    snap=BASE/'snapshot'
    require({p.relative_to(snap).as_posix()for p in snap.rglob('*')if p.is_file()}==set(subset)and len(subset)==157,'inventory')
    for n,item in subset.items():
        require(digest(snap/n)==digest(LIVE/n)==item['sha256'] and (snap/n).stat().st_size==item['bytes'],'bytes '+n)
    table={}
    for tag in [*a['all'],c['newly_verified']]:
        agreed=[]
        for root in ([LIVE,snap] if tag in a['all'] else [LIVE]):
            for arm in 'AB':
                cfg=read(root/arm/tag/'contract.json')
                m,state,tape,stats=b.fetch(root,arm,tag,'groups',cfg['budget'])
                require(m['end']['commands']>=cfg['budget'] and m['end']['updates']==state['counters']['updates'],'budget')
                agreed.append(dict(receipt=b.receipt(m),state=b.fingerprint(state),tape=sha(tape),end=m['end']))
        require(all(t==agreed[0]for t in agreed),'copies')
        table[tag]=agreed[0]
    require(len(table)==11 and table[a['next']]['receipt']==c['paired']['confirmed'] and table[a['next']]['state']==c['paired']['state'],'boundary')
    sd=save(OUT/'files.json',subset)
    r=dict(first=digest(FIRST),next=digest(NEXT),registration=a['source'],code=digest(Path(__file__)),scope='technical files only',
           files=sd,entries=len(subset),bytes=sum(t['bytes']for t in subset.values()),paired=table,archives=10)
    save(OUT/'verified.json',r)
    print(name(OUT),r['entries'],r['bytes'],len(table),table[a['next']]['receipt']['key'])
if __name__=='__main__':run()
