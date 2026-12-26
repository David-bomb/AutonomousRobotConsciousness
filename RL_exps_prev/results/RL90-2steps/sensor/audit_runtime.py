"""Проверка экспортируемого интерфейса на физических ранних состояниях общего dev."""
from sensor_train import *
from sensor_council import load
import ctypes as ct
import platform
import sys

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--run',required=True);p.add_argument('--index',default=0,type=int);p.add_argument('--maps',default=100,type=int);p.add_argument('--published',action='store_true');a=p.parse_args();torch.set_num_threads(1)
    filename=HERE/a.model;local=load(filename.read_bytes());ctrl=local
    lock=json.loads((HERE/'frozen32.json').read_bytes())
    assert file_hash(filename)==lock['weights']
    assert all(file_hash(HERE/name)==digest for name,digest in lock['sources'].items())
    if a.published:
        module=import_module('results.RL90-2steps.sensor.sensor_council')
        published=Path(module.__file__).parent
        assert file_hash(published/'council.pt')==file_hash(filename)
        for name in ('sensor_policy.py','sensor_council.py','beliefs.dll','induced.dll','mission_beliefs.dll'):
            assert file_hash(published/name)==lock['sources'][name]
        ctrl=module.load()
    bank=rows('dev');cases=[];n=0
    for r in bank[::max(1,len(bank)//a.maps)][:a.maps]:
        episode=json.loads((HERE/a.run/(r['name']+'.json')).read_bytes())['trips'][a.index];env=Environment(student.level(r),health_period=2);ctrl.reset();prev=(None,None)
        for ch in episode['actions']:
            v=env.view
            if cp.complete(v.memory):break
            assert ctrl.previous==prev
            explicit=ctrl.scores(v,prev);assert ctrl.previous==prev and explicit.shape==(8,)
            if a.published and env.steps==0:assert np.array_equal(local.scores(v,prev),explicit)
            stateful=ctrl.scores(v);assert np.array_equal(explicit,stateful) and int(stateful.argmax())==int(ch)
            assert ctrl.previous==(v.fuel_distance,v.repair_distance);prev=ctrl.previous;n+=1;env.step(MOVES[int(ch)])
        cases.append([r['name'],env.steps])
    sources={}
    for key,module in list(sys.modules.items()):
        if key.startswith(('maze.','results.E-0016.')):
            name=getattr(module,'__file__',None)
            if name:
                path=Path(name).resolve();sources[path.relative_to(ROOT).as_posix()]=file_hash(path)
            for lib in vars(module).values():
                if isinstance(lib,ct.CDLL):
                    path=Path(lib._name).resolve()
                    if path.is_relative_to(ROOT):sources[path.relative_to(ROOT).as_posix()]=file_hash(path)
    write(HERE/'runtime-audit.json',dict(weights=file_hash(filename),published_default_loader=a.published,states=n,cases=cases,order=[m.name for m in MOVES],python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,platform=platform.platform(),upstream_sources=sources));print('matched physical actions',n,flush=True)
if __name__=='__main__':main()
