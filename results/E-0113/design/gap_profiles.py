"""Paired diagnostic of the 13 frozen outcomes in A-E. No environment, cards or model."""
import json
import hashlib
from collections import Counter
import statistics
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import scope113 as s

# Each line contains id, registration, completion, nomination, outcome stamp, verification and diagnosis.
PINS="""course-96201 deee6a8b88de3f55d8f2afc8c38727b6df79836406e7a2d7fcf43f3c87f20160 0daa034bbfb4f8d2e4708d1b04df438f26571115db9af8c3c02f4b6c0de11d47 72884e749b6c26f17b5f5941f677e96dcd59d3d2cb9d77c1428ef81e1b25fd8a 4a4a4d80411225713e780d5870d818679b648ec372893473e7afb3c4e689a84e 2f86bbe7590a51338816a9f1e65562352c0ee97567925cba01dbff3d00f7f9c5 d3a673df3519aa2910d10e986db8d179447116afff8d69a661cd7ec53528a6a6
course-96202 655cc820f196ce5bab3ef8b2467289e97cf19bea9c4b03b8f194a0d50079c3db 1f5f185419232b60751534b96f3640eff31ef56d1cc90a7abaf4e27e0f2bea11 0d817eff61c89474dff7f3f4ad19b2c8bf7ddbb93faec453383f9a946e2d997f f436409268257ba3eb817f1f62d38777a164ab510bf3f3ae9e5d0e4c5c9560d5 3496b31ff3d3393c3b6f345109467091357d361a12af348af28580c8db326631 feb8cd25cd4d5c2aee33e21e382e2b49559633a2a1a5ed2b4f6af7e860bcdcf0
course-96203 ebd6636036fd6ea39ba93f551324c761b96fe5bbc37b0317cbe1e6760c0dd1c2 7c991e6f0d24c32b5bca5f3ab522c322beb6702d6f9d7628d77a70ecfb653bb8 9d06fbaab2716e09905d285da5520794acd1ad5fcba94dccce5af8b2772a666a 17d952ee66103ff39f696963cdf53919eaebe72429a75c0fb0bc54b79428f93f 92f99e0d27bff26314c29b331d7ee71cd18096c3942986cd65306546d9a65b7c f0907a45abecb7b93121232840bbe3251184e98dbd98f613a3f42bbe273471bf
cap-96201 8aa0baf0aa678bd1177f99f1b85c257bb1dc247050b214fc279698da122836ce a7928b2e88e5cc6fcc9c59e0f92d89151427445707bfa7153434c91d466fa31d 556a2da46d090e095bece646e67545757d3c8d5dc063d7b0c9b088cbbd18401a dd8b45982a4c11c0368649b14d98726f4fba25e5e597c46c729fddc3374a51e1 a829e30439ed146122b75e029ec4499e5e28e1c22abecf96c95eae590b9af4b9 6fe86847acce3ca85c9defb79dae7b09da37f71df54062deabb32469ec028853
cap-96202 e72e9f22fe79cd3454f40e7e22620efa1a9b166ccbea38ed664f76d7bcba4801 f3112128743949ef04cbf60840dd2096c97a327f01ee7aec39e015c3ac1ff47f 4d6941473e62e8eadf48b8509d5fec6d4d59c9a00b236dfcfe5daf8e6890a752 70974a1dfe5341f8fbe56d3e3b5fc895110a4683e958cb86f026be5f77d14a87 dbcc011edffe5aaac6f5fef191cb950217a7d097403a731a4d64ae67e59d60f1 90de8aae6cdcba9edaf65d9baa67d3fdadf1b1dd71067d17eb80fb70347bfc4a
cap-96203 63822bc97157f430f27abc997784fa2235a2c3207d54ff1dbbf407a3bb6dcb67 f05aa54e1faa2b819f0d21197fabc7f76ca8320c8d3b5c1cf570b9f687b488cf 9525793b11c48f3611a0402fdbf894be179a72248f5c109a704fb5c228795fa9 1b49fc0c2982844c730e68df8e312bc1772be542b37dd915c81fed84bb1e16eb 58cb6b8d5c1febac40922699b24567a39b74d073f07624f5aed5ff58634731b7 ad23a57389ea853d21d5a6b91afb2fd97b3fc8ad423292715093d42b6e37249b
c-station-96201 bf43e024ac42c738b7bffcd0f5b783394a5b95093d93040799cae0031b156163 ef97c6f186011904ab89d08f4d9f4ac391261ceb0d75ddbcf9c1152f1a687e7e 8b8def7e47228e6f23432b31bac0131cbae25e3bfdb67366820bf5e4a7e3bbee a8b8ca75e61dae985f9d7a816324417a08e6ab561fbcecc9ce2e8bfd21685cfa f28825bd942a92fa865735ebb5bf3dccadfe5ce193ee4152eaf0967c39a2cdd4 64dff173671a572fcdbe5861dc42c6dfd082b0ffb0743bdf7ec037837cc4c6e1
c-plain-96202 eef4338e6dcb815b579529e51ec45f1d4d7ce30b1c696c56ca2aab64861ecf24 ccd181aeb486472dbf17615b998397ca6e6ec44cca40ec2adb38f073dbd961e7 2d7975d092e38b1b7c30177906c1d7c88688e82a9963bfe5e51beb23f7b8b152 62cf6a571c0ba8c6544380616e22ef23ecea545841314fe0028a86a8cbf108e4 d9f360ee16268712ebe3e14fe75e5c47607a94f4d45d4de6b02da29bc251fd7c 002b43bc0cd915a36f895ecfe73e6773e80fef0cd89d9316bd72f1dac2fab5f3
c-plain-96203 bc01f5d2b3b84dbbecf9ad9fc0491bbb03b36d9f7abb45dc6d762d7093992fc6 160f063ec2290ad3b71e23dde869988a5b052db9753269d99db781dfa63736f4 e02f28b4bb323124658c0a211378e9ee954118ad6f881b84262d9aeae1fc9a77 2f121e07c9e2999f4c6913d267f4b306e3dc0356ccaa4156ded10640efb5a17e 29fed7cd54dc735807fed6568627c729059ae8612f82f7e19559319492ccb712 16ac50c93db481942c2fa1c1306a057b36e357e4736e9e899081a869d7dcd5db
d-exits-96201 6e8c34fad251e1cde6dee8506101ca481b1a8d85e9f074560183e90a3bf4dcae 30299e3455e82d87f332da3bb07b944bda905b365db7cf592d7830a140f639a8 90385bb233bc3ad8fed1b652cc7b94c788aa14f4bb94d7eb374d10ea73f730ed 59bfb1f901004533767b5426f4c1c88ee6778a7d3b8b15c6bc9931a56f965e6b 30116143aa5be40cbb7eb6ff337bd8b844c271006d9a28a3ab80fee0ab490697 1d234b68407c982b5107c0bf9bf28544da0f34594ad29a3dd8831ddab6509b8a
d-exits-96202 458c1b7f6559a975b9bb33e3f19edde7fcf0ed3e6864be4865a35dd59be13695 57d768144c147b62ce077c8250b8e43d63e2305b2ddd0480d8c74f5ca557511b 290e4a8826607d1702dd45852e8166cd5fb1f553e0e82e99ceaaa353b9abcdcb e63d8940b457f4c4400a559d83192ca3668dab370d3bf178d6f9961855d912b4 46e3548e42e4e2af582628a3b09901d579ffe1c1b49ab157978ade604f17c741 e0953eeae10e54367b69c5c559c25eea4d6a6355dd1134c3452c776e539a9f64
d-exits-96203 5ee4432cbda623dda8b9a248605e79b6f269e71fcaa52715167aa014115eae6e cfd2a6584c94d82264b3286ea536182d470c6e21d373190ac8268d5156b74ee8 d5c7e124beba06df6686280573aac48aa409893de7e82716716595cece575e5e 65bd0e3c5f09348ef706cff6eaf645c62b89f6916ecdc963221c48a4033d1824 1c91d8e22be325b69d1770ac816ba9aa69fac0faecdc5b407d0d2b54f25902b2 a2b78097fe59cf5cd372d4c0d2eb022a0501097673b819ad238ba81ff8b686c6
e-win-96203 0eb497654e86456444dd1d2e9a8d8275675bcddb9c205bb9206ea3e4600c0e98 f5f8e53512bac543f4d58863764135824ad7d5e20d0569e64ce6d488405e9b3d 4a3cffee891c153a43a9c4d549ec216fdddd5bfcfca80b9e8945ecc5107ac190 bd18b92092c035e9a0edaa18352d511af6e1964b1498eb00b3a3bdec84c4d5ad 1a657461882df0e83ff9563ac0a5dd22c724ccdfb2ac801c1c7d98633eb77b55 824d1503099c5425e59aa388f2b6580388754d760b10a5ab59893c1946a1b5e3"""
SERIES=["ac7b5325f7728469d114eb00fc12e93a827538cb3e6d1ea806f8bb2692a5e704","49bafde7b00f95d498aec49a7e5584737e7460aee1731adb2d5c7e5f4bf7d725","5060805e1a0ef6f71cd2d159420f35ba744d7caeb0baceeb5cd958155f28d471","2f21e9dcccc912f633cf075af7da0140f6db5d6e56130fa774f53cae34e43bd7","16a6d678320a42839accaf14e38b451f3598c8544a5a0a4cfb548b0286e61d80"]
CODE='aab64ec89b005da40470a818899c0ffcdbbfa075bb789a0fed295e59f9fc7dc9'
LEARN='d8ca89c19d91993b7dc395db5c0312fabd019bd87f84094cfae97ead857c9e81'
SIZES={'on_path':77,'detour':8,'optional':15}


def registration():
    return dict(source=s.sources('design/gap_profiles'),cohort=[v.split()for v in PINS.splitlines()],
                series=dict(zip('abcde',SERIES,strict=True)),diagnostic=CODE,geometry=LEARN,
                panel=s.DEV_SHA,labels=s.LABEL_SHA,archive=s.M1_SHA)


def read_cohort(meta):
    assert s.digest(s.HERE/'design'/'diagnose.py')==CODE
    geometry=s.HERE/'design'/'course_geometry.json'
    assert s.digest(geometry)==LEARN and s.read(geometry)['all']['n']==900
    assignments={}
    for k,h in meta['series'].items():
        p=s.HERE/'reports'/f'series-{k}.json'
        assert s.digest(p)==h
        report=s.read(p)
        assert len(report['members'])==3
        for v,n in zip(report['members'],report['scores'],strict=True):
            if n is None:
                assert k=='e' and not v['qualified'] and v['dev']is None
                continue
            label=v['id'] if k in 'ab' else v['winning_id']
            assert v['dev']['wins']==n and label not in assignments
            assignments[label]=n
    records={}
    archive=None
    for label,reg,end,nom,out,verified,diagnosis in meta['cohort']:
        run=s.HERE/'runs'/label
        scores=s.HERE/'scores'/label
        file=s.HERE/'reports'/('diagnose-'+label+'.json')
        assert s.digest(file)==diagnosis and s.digest(run/'registration.json')==reg
        assert s.digest(run/'complete.json')==end and s.digest(scores/'nomination.json')==nom
        assert s.digest(scores/'dev'/'verified.json')==verified
        approval=s.read(scores/'dev'/'verified.json')
        token=s.read(scores/'nomination.json')
        report=s.read(file)
        assert report['panel']==s.DEV_SHA and report['labels']==s.LABEL_SHA and report['m1']==s.M1_SHA
        assert report['proof']==verified and report['code']==CODE and report['source']==approval['control']
        assert approval['reg']==reg==report['reg']==token['reg'] and approval['proof']==nom and approval['result']==out
        assert approval['ref']==token['selected']
        current={}
        reference={}
        for row in report['maps']:
            q,a,b=row['name'],row['current'],row['archived']
            assert q==a['name']==b['name'] and a['skill']==b['skill'] and a['family']==b['family']
            assert a['lower_bound']==b['lower_bound']
            for record in (a,b):
                # The count is a property of a trajectory, including repeated visits to a site.
                visits=record['station_count']
                received=record['types_received']
                assert type(visits)is int and received in ('none','F','R','FR')
                assert (visits==0)==(received=='none') and (not visits or set(received)<=set(record['legal']))
                assert (len(received)if visits else 0)<=visits<=record['steps']-record['bumps']-record['win']
            assert row['pair']==f"{int(b['win'])}{int(a['win'])}"
            current[q]=a
            reference[q]=b
        assert len(current)==len(report['maps'])==100
        assert sum(x['win']for x in current.values())==report['aggregate']['success']==approval['success']==assignments[label]
        assert sum(x['steps']for x in current.values())==approval['commands']
        assert not archive or reference==archive
        archive=reference
        records[label]=current
    assert list(records)==list(assignments) and len(records)==13
    assert Counter(x['skill']for x in archive.values())==SIZES and sum(t['win']for t in archive.values())==50
    assert sum(t['steps']for t in archive.values())==9975 and list(sorted(Counter(x['family']for x in archive.values()).values()))==[10]*10
    return archive,records


def profile(rows):
    n=len(rows)
    losses=[r for r in rows if not r['win']]
    stages=Counter()
    service=Counter()
    repeated=Counter()
    onset=[]
    detected=[]
    for r in losses:
        p=r['repeated_input']
        if r['inconsistent_actions']:
            repeated['indeterminate']+=1
        elif not p:
            repeated['none']+=1
        else:
            repeated[p['kind']]+=1
            onset.append(p['begin'])
            detected.append(p['begin']+p['period'])
        for k,v in r['stages'].items():
            stages[k+'_'+v]+=1
        if r['types_received']=='none':
            service['none_in_window' if r['visible']=='none' else
                    'seen_no_legal_entry' if r['legal']=='none'else 'seen_entry_missed']+=1
        elif r['lower_bound']!='none' and set(r['lower_bound'])-set(r['types_received']):
            service['missing_lower_bound_type']+=1
        else:
            service['received_covers_lower_bounds']+=1
    assert sum(repeated.values())==sum(service.values())==len(losses)
    return dict(n=n,wins=n-len(losses),failures=len(losses),reason=dict(Counter(r['reason']for r in losses)),
                stopped=dict(Counter(r['status']for r in losses)),repeats=dict(repeated),
                repeat_sample=len(onset),median_first_index=statistics.median(onset)if onset else None,
                median_second_index=statistics.median(detected)if onset else None,
                first_pair_from_start=onset.count(0),received_status=dict(service),stages_by_type=dict(stages))


def summary(ids,archive,records):
    n=len(ids)
    totals={i:sum(r[i]['win'] for r in records.values())for i in ids}
    def all_in(predicate):
        return [i for i in ids if predicate(totals[i],archive[i]['win'])]
    any_=all_in(lambda v,b:v>0)
    lost=all_in(lambda v,b:v==0 and b)
    won=all_in(lambda v,b:v>0 and not b)
    total=len(records)
    return dict(n=n,models=total,archive=sum(archive[i]['win']for i in ids),at_least_one=len(any_),
                no_wins=n-len(any_),all_win=sum(v==total for v in totals.values()),
                missed_by_all_vs_M1=len(lost),at_least_one_extra=len(won),
                wins_histogram=dict(Counter(str(v)for v in totals.values())),
                counts={k:sum(v[i]['win']for i in ids)for k,v in records.items()},
                persistent_misses=profile([v[i]for i in lost for v in records.values()]))


def breakdown(ids,archive,records):
    labels=sorted({archive[i]['family'] for i in ids})
    def part(field,k):
        return summary([i for i in ids if archive[i][field]==k],archive,records)
    return dict(total=summary(ids,archive,records),families={k:part('family',k)for k in labels},
                classes={k:part('skill',k)for k in SIZES})


def compute(key):
    meta=registration()
    assert key==s.sha(s.pack(meta))
    archive,records=read_cohort(meta)
    ids=list(archive)
    selected=dict(list(records.items())[:12])
    comparable={k:breakdown(ids,archive,{n:v for n,v in selected.items()if n.endswith(k)})
                for k in ('96201','96202','96203')}
    per={}
    for k,v in records.items():
        per[k]=dict(all=profile(list(v.values())),lost_vs_M1=profile([v[q]for q in ids if archive[q]['win'] and not v[q]['win']]),
                    gained_vs_M1=profile([v[q]for q in ids if not archive[q]['win'] and v[q]['win']]),
                    classes={label:profile([v[q]for q in ids if archive[q]['skill']==label])for label in SIZES})
    e=records['e-win-96203']
    d=records['d-exits-96203']
    paired={}
    for k in SIZES:
        rows=[q for q in ids if archive[q]['skill']==k]
        paired[k]=dict(n=len(rows),changes=dict(Counter(str(int(d[q]['win']))+str(int(e[q]['win']))for q in rows)))
    assert not s.READS and meta==registration()
    return dict(key=key,inputs=meta,all=breakdown(ids,archive,records),matched=breakdown(ids,archive,selected),
                matched_by_seed=comparable,individual=per,paired_DE_96203=paired,
                limitations=['Development outcomes, correlated and selected. Union is not a policy.',
                'Repeated input is not a timestamp for an erroneous action. Zero-based indices.',
                'The records omit the first chosen action, individual service times and first error.',
                'Sensors expose coordinates separately from 3x3 window visibility.',
                'Service coverage uses resource lower bounds. No causal inference. Counts are marginal.'])


if __name__=='__main__':
    s.install('report')
    mode,signature=sys.argv[1:]
    assert mode in ('write','check')
    p=s.HERE/'design'/'gap_profiles.json'
    if mode=='write':
        assert not p.exists()
    content=compute(signature)
    if mode=='write':
        print(s.put(p,content))
    else:
        assert s.read(p)==content and s.digest(p)==s.sha(s.pack(content))
        print(s.digest(p))
