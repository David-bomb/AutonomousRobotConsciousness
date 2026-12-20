"""H-20. Controlled inclusion of the predeclared historical provider, only after documented bank review. Never certify a failed gate."""
from drive_roads112 import *
import drive_roads112 as rd
CONDITIONAL=set(['endpoint'])
def conditional(k):
    setup()
    require(k in CONDITIONAL,'no generic override')
    src=ROAD/(k+'-bank')
    vote=read(src/'A/done.json')
    require(vote==read(src/'B/done.json') and not vote['detail']['gate'] and (src/'STOP').is_file() and not (src/'verified.json').exists(),'failed gate is preserved')
    for s in ('A','B'):require(bundle(src,s)[1]==vote,'evidence')
    f=X/'checks/endpoint-review'/digest(X/'gatecheck112.py')[:10]
    fact=read(f/'verified.json')
    require(k=='endpoint' and not fact['entry'] and fact['reviewed']==1100 and fact['maps']==digest(f/'cases.json'),'review')
    require(read(f/'registration.json')['same']==vote and fact['registration']==digest(f/'registration.json'),'same probes')
    impact=X/'checks/endpoint-impact'/digest(X/'roadimpact112.py')[:10]/'verified.json'
    require(impact.exists() and read(impact)['registration']==digest(impact.parent/'registration.json'),'prior effect')
    cfg=program(k)
    require(set(cfg)=={'grpo-g4-grpo-s95002-endpoint-'+s for s in ('prefix','suffix')},'branch count')
    parents=[early_source(arm)[0]for arm in 'AB']
    require(parents[0]==parents[1]==read(src/'registration.json')['spec']['teacher'],'own B12')
    plan=dict(kind=k,start=parents[0],material=vote,layout=read(LAYOUT/'verified.json')['raw'],order=list(cfg),registered=cfg,
              seed=95002,segments='complete groups, physical commands',gate=False,diagnostic=True,eligible_by_probe=False,
              restriction='H-20 fixed configuration only. No claim to repeat automatic entry. Compare with vs without these candidates.',
              evidence=digest(f/'verified.json'),history=digest(impact),refusal=digest(src/'STOP'))
    return paired_register(roads_tag(k),plan,[*ROAD_CODE,Path(__file__),Path(rd.__file__),*raw_inputs(),X/'resolved.json',f/'verified.json',impact,src/'STOP'])
if __name__=='__main__':
    k,mode=sys.argv[1:3]
    if mode=='run':
        conditional(k)
        run_pair(Path(__file__),roads_tag(k),[k])
    else:
        require(k in CONDITIONAL and read(roads_tag(k)/'registration.json')['spec']['diagnostic'],'unmarked control')
        issue_road(k,mode)
