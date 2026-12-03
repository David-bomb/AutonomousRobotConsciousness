from pathlib import Path
from functools import lru_cache
from collections import deque
import hashlib,importlib,json,os,sys

HERE=Path(__file__).resolve().parent
DIP=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'))
RUN=DIP/'results/RL90-2steps';SURVEY=RUN/'survey'
sys.path.insert(0,str(DIP))
from maze.grid import destination
from maze.interface import Move,Observation
from maze.environment import Environment,Status
from maze.levels import Level
MOVES=tuple(Move)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.partial')
    t.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf8');t.replace(p)
def read(p):return json.loads(p.read_bytes())
def env(row):
    return Environment(Level.parse('\n'.join([row['name'],f"{row['fuel']} {row['health']}",*row['grid']])),health_period=2)
def legal(v):return [a for a,m in enumerate(MOVES) if destination(v.window,(1,1),m) is not None]
def q9(v,pair):
    return importlib.import_module('results.RL90-2steps.origin.arrival-arbitration.sources').q9(v,pair)
def step(e,a):
    v=e.view;e.step(MOVES[a]);assert e.moved
    return v.fuel_distance,v.repair_distance
def snapshot(v):return [v.memory,v.window,v.position,v.dx,v.dy,v.fuel_distance,v.repair_distance,v.fuel,v.health,MOVES.index(v.last_move) if v.last_move is not None else None,v.moved]
def restore(d):return Observation(tuple(d[0]),tuple(d[1]),tuple(d[2]),*d[3:9],MOVES[d[9]] if d[9] is not None else None,d[10])
@lru_cache(1)
def gate_fn():return importlib.import_module('results.RL90-2steps.survey.fuel_gate').gate
def eligible(v,slack=5):return 0<(v.fuel_distance or 0)<=24 and gate_fn()(v,slack,True) and len(legal(v))>1

@lru_cache(2048)
def public_goal_bound(memory,start,goal):
    h=len(memory);w=len(memory[0]);queue=deque([(start,0)]);seen={start}
    while queue:
        (x,y),d=queue.popleft()
        if (x,y)==goal:return d
        for m in MOVES:
            dx,dy=m.value;xx=x+dx;yy=y+dy
            if not (0<=xx<w and 0<=yy<h) or (xx,yy) in seen:continue
            if '#' in (memory[yy][xx],memory[y][xx],memory[yy][x]):continue
            seen.add((xx,yy));queue.append(((xx,yy),d+1))
    return 10000

def safe_gate(v,slack=5):
    if not eligible(v,slack):return False
    if max(abs(v.dx),abs(v.dy))>v.fuel:return True
    x,y=v.position
    return public_goal_bound(v.memory,(x,y),(x+v.dx,y+v.dy))>v.fuel

