"""Launch in separate processes, no side can read the other's policies or tapes."""
from scope112 import *
import subprocess,time
ROOT=X/'early'
def start(label,cut):
    file=ROOT/(label+'-'+utc().replace(':','-')[:19]+'.log')
    with file.open('xb') as f:
        return subprocess.Popen([sys.executable,'-B','-u','-X','utf8',str(X/'early112.py'),label]+(['cut'] if cut else []),stdout=f,stderr=subprocess.STDOUT)
def main():
    require((A/'seal.json').exists(),'archive not verified')
    require(not (ROOT/'STOP').exists(),'new report on prior error required')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',str(X/'early112.py'),'register'],check=True)
    jobs={a:start(a,a=='B' and not (ROOT/'B/planned-cut.json').exists()) for a in ('A','B')}
    print('jobs',{k:v.pid for k,v in jobs.items()},flush=True)
    error=False
    while jobs:
        for a,p in list(jobs.items()):
            ret=p.poll()
            if ret is None:continue
            print(utc(),a,ret,flush=True)
            if ret==42 and a=='B' and not error:
                require((ROOT/'B/planned-cut.json').is_file(),'unplanned exit')
                jobs[a]=start('B',False)
            else:
                if ret:
                    error=True
                    if not (ROOT/'STOP').exists():save(ROOT/'STOP',dict(utc=utc(),error=a,returncode=ret))
                del jobs[a]
        if jobs:time.sleep(2)
    require(not error,'worker failed')
    done=[read(ROOT/a/'done.json') for a in ('A','B')]
    require(done[0]==done[1],'closure')
    save(ROOT/'verified.json',done[0])
if __name__=='__main__':main()
