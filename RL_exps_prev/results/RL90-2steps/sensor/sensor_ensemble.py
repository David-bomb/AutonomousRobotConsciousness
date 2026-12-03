"""Объединение голов сравнения с разной случайной инициализацией."""
import argparse,hashlib,json
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('models',nargs='+');args=parser.parse_args();models=[torch.load(HERE/name,weights_only=True,map_location='cpu') for name in args.models];pack=models[0]
    for m in models[1:]:
        assert m['n']==pack['n'] and m.get('mission')==pack.get('mission') and m.get('geometry')==pack.get('geometry')
        assert all(torch.equal(v,m['prior']['state'][k]) for k,v in pack['prior']['state'].items())
    pack['extra_states']=[m['state'] for m in models[1:]];torch.save(pack,HERE/args.output)
    manifest={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in [*args.models,args.output]};(HERE/args.output).with_suffix('.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
if __name__=='__main__':main()
