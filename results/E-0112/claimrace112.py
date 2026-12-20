"""M-45. Cross-process check on the local filesystem. No policy, maps, simulator or CUDA involved."""
from scope112 import *
import cutlist112
import claim112 as lock
import time,subprocess
ENTRY=Path(__file__);BASE=X/'checks/concurrent-files'/digest(ENTRY)[:10]
def child(tag):
    require(tag in ('a','b'),'bad ID')
    for j in range(24):
        d=BASE/str(j)
        mode=tuple(lock.MARKERS.values())[j%2]
        same=d/mode
        require(not same.exists(),'trial already issued')
        save(d/(tag+'.json'),dict(stage='ready',module=digest(lock.ENTRY)))
        deadline=time.monotonic()+80
        while not all((d/(p+'.json')).is_file()for p in ('a','b')):
            require(time.monotonic()<=deadline,'barrier timeout');time.sleep(.002)
        try:
            h=lock.reserve(same,dict(teacher='mock',case=j))
            claimed=True
        except FileExistsError:
            claimed=False;h=None
        save(d/(tag+'-end.json'),dict(claimed=claimed,hash=h))
def run():
    path=BASE/'verified.json';h=digest(lock.ENTRY)
    if not BASE.exists():
        children=[subprocess.Popen([sys.executable,'-B','-u','-X','utf8',str(ENTRY),v])for v in ('a','b')]
        require([p.wait()for p in children]==[0,0],'children')
    result=[]
    for j in range(24):
        d=BASE/str(j);markers=tuple(lock.MARKERS.values())
        require(all(read(d/(t+'.json'))==dict(stage='ready',module=h)for t in ('a','b')),'readiness')
        events=[read(d/(t+'-end.json'))for t in ('a','b')]
        winners=[i for i,t in enumerate(events)if t['claimed']]
        expected=sha(pack(dict(teacher='mock',case=j)))
        require(len(winners)==1 and events[winners[0]]['hash']==digest(d/markers[j%2])==expected and
                events[1-winners[0]]['hash']is None,'multiple claims')
        result.append(dict(number=j,marker=markers[j%2],winner='ab'[winners[0]],intent=expected))
    print(name(BASE),save(path,dict(driver=digest(ENTRY),claim=h,attempts=48,won=len(result),trials=result)))
if __name__=='__main__':
    if len(sys.argv)>1:child(sys.argv[1])
    else:run()
