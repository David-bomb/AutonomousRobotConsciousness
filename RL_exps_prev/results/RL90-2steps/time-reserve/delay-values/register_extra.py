"""Additional geometry-held-apart sampling for true W9 proposals at recovery boundaries."""
from banks_delay import HERE,lines,digest,save,put,make,generator
def main():
    ex=set((HERE/'excluded.txt').read_text().split())
    for f in [*HERE.glob('*-maps.jsonl'),*(HERE/'fresh').glob('*.jsonl')]:ex.update(r['geometry'] for r in lines(f))
    initial=len(ex);root=HERE/'extra';root.mkdir(exist_ok=True);G=generator();seen={}
    for j in range(40):
        f=root/f'new-{j:03}.jsonl'
        if f.exists():
            ids={z['geometry'] for z in lines(f)};assert not ex&ids;ex.update(ids)
        else:put(f,make(G,891139000+j,ex))
        seen[f.name]=digest(f)
    save(HERE/'extra-registration.json',dict(new_geometries=4000,seeds=[891139000,891139039],excluded_before=initial,final_registry=len(ex),files=seen,objective='Run the actual frozen W9 on independently simulated partial frames selected by curve differences, then fit the relative action values.'))
if __name__=='__main__':main()
