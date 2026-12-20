from scope112 import *
import collections,itertools,math
def profile(file,cuts):
    digest=hashlib.sha256();u=c=0;counts=collections.Counter();details=[];span=[];ex=[];co=0
    with file.open('rb') as a:
        for i,line in enumerate(itertools.islice(a,cuts['groups']),1):
            digest.update(line);v=json.loads(line)
            n=v['commands']-c;delta=v['updates']-u
            require(v['group']==i and sum(r['steps'] for r in v['rides'])==n and c<cuts['cutoff'] and delta>=0,'tape')
            c+=n;u+=delta;co+=sum(r['steps'] for r in v['rides'] if r['actual_return']>0)
            if v['accepted']:span.append((n,len(v['rides'])))
            counts['success']+=v['wins'];counts['n']+=1;counts['accepted']+=v['accepted'];counts['varying']+=v['varying']
            counts['positive_norm']+=int(v['max_grad']>0)
            if delta:
                x=sum(s[0] for s in span);m=sum(s[1] for s in span)
                ok=[delta==2*math.ceil(x/48),delta==2*len(span),delta==2*math.ceil(m/4),delta==2]
                for k,yes in zip(('minibatch','start','sequence','pair'),ok):counts[k]+=int(yes)
                counts['max_starts']=max(counts['max_starts'],len(span))
                counts['flush']+=1
                if not any(ok):ex.append([i,delta,x,m])
                span.clear()
            if c>=cuts['contracts'][len(details)][0]:
                details.append([c,i,u])
    require(not span and digest.hexdigest()==cuts['prefix'] and c==cuts['actual'] and u==cuts['updates'],'incomplete')
    return dict(counters=dict(counts),budgets=details,rules=[t for t in ('minibatch','start','sequence','pair') if counts[t]==counts['flush']],positive_steps=co,unexplained=ex[:4])
def main():
    j=read(X/'resolved.json')['registrations'];res={};groups=collections.defaultdict(list)
    for a,r in j.items():
        data=profile(F/'runs'/a/'groups.jsonl',r)
        res[a]=data;c=r['contracts'][0][-1]
        groups[tuple(data['rules'])].append(c.get('course',c['method']))
    print({','.join(k):dict(collections.Counter(v)) for k,v in groups.items()},flush=True)
    save(X/'checks'/('account-'+digest(Path(__file__))[:10]+'.json'),res)
if __name__=='__main__':main()
