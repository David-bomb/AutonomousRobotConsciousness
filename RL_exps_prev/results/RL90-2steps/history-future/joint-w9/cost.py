"""Inclusive timings and raw-only parity on a label-independent historical sample."""
import hashlib,json,time
from banks import P,write
import joint_model as J
def main():
    rows=[json.loads(f.read_bytes()) for f in (P/'historical').glob('*.json')];assert len(rows)==129
    rows.sort(key=lambda r:hashlib.sha256(('latency v1 '+r['geometry']+r['id']).encode()).digest());out=[]
    for r in rows[:20]:
        v,old=J.core.unpack(r['obs']);ref=r['prediction'];times={}
        for k,fn in [('base',lambda:J.base_scores(v,old)),('old',lambda:J.paired.assess(v,old,ref['own'])),('future',lambda:J.estimate(v,old)),('raw',lambda:J.unfiltered(v,old))]:
            t=time.perf_counter();result=fn();times[k]=time.perf_counter()-t
            if k=='base':assert int(result.argmax())==ref['own']
            if k=='old':assert result['fields']['policy']['selected']==ref['prior']['policy']['action']
            if k=='future':
                assert result['actions']==ref['actions'] and result['strict']==ref['strict'] and result['scores']==ref['scores']
            if k=='raw':
                assert result['raw']==ref['raw'] and result['scores']['4']['raw']==ref['scores']['4']['raw']
                assert result['prior']['raw']==ref['prior']['raw'] and result['actions']['4']['raw-H24']==ref['actions']['4']['raw-H24']
                for key in result['raw']:
                    for p,(ours,other) in enumerate(zip(result['worlds'][key]['traces'],ref['worlds'][key]['traces'])):
                        assert ours['phase']==other['phase']==p and ours['alternative']==other['alternative'] and ours['own']==other['own']
        times['strict_inclusive']=times['future']+times['old']+times['base'];out.append(dict(id=r['id'],times=times,worlds=ref['total'],strict=ref['supported']))
        for mode in J.MODES:
            if mode in ('wave9','old'):continue
            assert J.runtime_action(v,old,ref['own'],mode)==ref['actions']['4'][mode]
    write(P/'inclusive-cost.json',dict(records=out,summary={k:{'sum':sum(r['times'][k] for r in out),'median':float(J.np.median([r['times'][k] for r in out]))} for k in out[0]['times']},
       method='Fixed 20 original cases selected by SHA of public record ID and geometry independent of physical labels. Same interpreter. Common W9/proposal caches warm across cases and across arms, including the trace part of raw following strict; process-start and import excluded. Strict inclusive includes base + old assessment + future.'))
    print('inclusive parity complete',flush=True)
if __name__=='__main__':main()
