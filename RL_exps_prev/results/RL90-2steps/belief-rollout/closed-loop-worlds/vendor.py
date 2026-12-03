"""Produce a local, auditable fork by inserting buffer writes after the original acceptance check."""
import hashlib,json,shutil
from pathlib import Path
p=Path(__file__).resolve().parent
s=p.parents[1]/'diplom-rl90/survey'
n=p/'native';n.mkdir(exist_ok=True)
files='paths.cpp joint_paths.cpp posterior.cpp conditioned_trees.cpp origin_witness.cpp mixed_worlds.cpp station_capacity.h capacity_worlds.cpp paths.bin'.split()
for name in files:
    if not (n/name).exists():shutil.copyfile(s/name,n/name)
def sha(t):return hashlib.file_digest(t.open('rb'),'sha256').hexdigest()
up={f:sha(n/f) for f in files};assert all(sha(s/f)==v for f,v in up.items())
src=(n/'capacity_worlds.cpp').read_text().split('int capacity_worlds(')[1]
src=src.replace('double* votes,int* stats)', 'double* votes,int* stats,unsigned char* maps,int* styles,int maximum,int tally)')
src=src.replace('stats[2]<16','stats[2]<maximum')
src=src.replace('        stats[2]++;stats[3+style]++;', '''        auto out=maps+stats[2]*w*h;
        for(int j=0;j<w*h;j++)out[j]=layout[j]=='#'?'#':'.';
        for(int j=0;j<5;j++)out[sites[j]]="FFRRB"[j];
        styles[stats[2]]=style;
        stats[2]++;stats[3+style]++;''')
src=src.replace('        capacity_votes(f.b,sites,p,fuel,health,votes);','        if(tally)capacity_votes(f.b,sites,p,fuel,health,votes);')
(n/'draw_generated.inc').write_text('extern "C" __declspec(dllexport) int draw_worlds('+src)
(n/'upstream.json').write_text(json.dumps(up,indent=2))
