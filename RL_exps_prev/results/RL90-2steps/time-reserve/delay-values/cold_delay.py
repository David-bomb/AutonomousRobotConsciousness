"""Exercise the published one-view ABI independently, including reset on reuse between maps."""
import argparse,importlib.util,json,sys
from pathlib import Path
from banks_delay import HERE,DIP,SUITE,digest,lines,save
DST=SUITE/'time-reserve/delay-values'
def main(only_bank=None,all_maps=False):
    sys.path.insert(0,str(DIP));from maze.environment import Environment,Status
    from maze.interface import Move
    from maze.levels import Level
    sp=importlib.util.spec_from_file_location('_cold_reserve',DST/'entry_delay.py');mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod);controllers={arm:mod.load((DST/name).read_bytes()) for arm,name in [('dense','selection.json'),('zero','zero-selection.json')]};moves=tuple(Move);stats={};bank_details={}
    for bank in ([only_bank] if only_bank else ('first','second')):
        maps=lines(DST/(bank+'-maps.jsonl'));tr=lines(DST/(bank+'-routes.jsonl'));summary=json.loads((DST/('student-'+bank+'-results.json')).read_bytes());indices=sorted({0,12,25,37,50,62,75,87,99}|{i for arm in controllers for field in ('gains','losses') for i in summary[arm][field]})
        if all_maps:indices=list(range(100))
        for arm,pol in controllers.items():
            steps=0
            for i in indices:
                r=maps[i];t=tr[i]['trips'][arm];aa=bytes.fromhex(t['actions']);e=Environment(Level.parse('\n'.join((r['name'],f'{r["fuel"]} {r["health"]}',*r['grid']))),health_period=2)
                while e.status==Status.RUNNING:
                    a=int(pol.scores(e.view).argmax());assert aa[e.steps]==a,(bank,i,arm,e.steps,a,aa[e.steps]);e.step(moves[a])
                assert e.steps==len(aa) and e.status.name==t['outcome'];steps+=e.steps
            stats[bank+'/'+arm]=dict(maps=len(indices),commands=steps);bank_details[bank]=indices
    name='cold-'+only_bank+'.json' if only_bank else 'cold-check.json';save(HERE/name,dict(loaded=str(DST/'entry_delay.py'),seals={n:digest(DST/n) for n in ('seal.json','zero-seal.json')},counts=stats,indices=bank_details,reused_controller=True,all_scored_actions_and_results_identical=True))
def combine():
    parts=[json.loads((HERE/('cold-'+bank+'.json')).read_bytes()) for bank in ('first','second')]
    assert parts[0]['seals']==parts[1]['seals'] and all(len(i)==100 for part in parts for i in part['indices'].values())
    merged={**parts[0],'counts':{k:v for part in parts for k,v in part['counts'].items()},'indices':{k:v for part in parts for k,v in part['indices'].items()}};save(HERE/'cold-check.json',merged)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bank',choices=('first','second'));p.add_argument('--all',action='store_true');p.add_argument('--combine',action='store_true');a=p.parse_args()
    combine() if a.combine else main(a.bank,a.all)
