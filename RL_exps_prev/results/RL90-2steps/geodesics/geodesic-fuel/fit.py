from common import HERE,read,write,sha
from ranking import fit_head

def main():
    paths=sorted((HERE/'supervision').glob('*.json'));records=[read(p) for p in paths]
    out={family:fit_head(records,extra,21819+extra) for family,extra in [('walk',False),('joint',True)]}
    write(HERE/'weights.json',out);write(HERE/'fit-manifest.json',dict(records={p.name:sha(p) for p in paths},
        heads={n:{k:h[k] for k in ('rows','pairs')} for n,h in out.items()}));print('fit',len(paths),[x['pairs'] for x in out.values()],flush=True)
if __name__=='__main__':main()
