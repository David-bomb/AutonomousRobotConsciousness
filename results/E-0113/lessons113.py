"""E-0113 training tasks and the official simulator. No route or hidden state goes to Navigator."""
from __future__ import annotations
import copy
import math
from functools import lru_cache
from dataclasses import dataclass
from collections import deque
from maze.environment import Environment, Status
from maze.grid import wave
from maze.interface import Move
from maze.levels import Level
from policy import BlindView
from route_length import shortest_finish
import scope113 as s

MOVES = tuple(Move)
CAP = .15
ALPHA = CAP/(math.log(2)+1+math.expm1(3)/2)


def penalty(t,length):
    s.check(0<length<=t,'shorter than a feasible path')
    x=(t-length)/max(2,length/2)
    if x<=1:
        return ALPHA*math.log1p(x)
    if x<=3:
        return ALPHA*(math.log(2)+(x-1)/2)
    if x>=6:
        return CAP
    return ALPHA*(math.log(2)+1+math.expm1(x-3)/2)


def original(row):
    return Level.parse('\n'.join((row['name'],f"{row['fuel']} {row['health']}",*row['grid'])))


def change(grid, point, value):
    x,y=point
    return (*grid[:y],grid[y][:x]+value+grid[y][x+1:],*grid[y+1:])


@dataclass(frozen=True)
class Task:
    source: str
    mode: str
    level: Level
    length: int
    direct: int
    station: tuple | None = None

    def record(self):
        L=self.level
        return dict(source=self.source,mode=self.mode,a=L.start,b=L.goal,fuel=L.fuel,health=L.health,
                    length=self.length,direct=self.direct,station=self.station)


class Map:
    def __init__(self,row):
        self.level=original(row)
        self.name=row['name']
        self.family=row['family']
        self.terrain=change(self.level.grid,self.level.goal,'.')
        self.cells=tuple((x,y)for y,t in enumerate(self.terrain) for x,c in enumerate(t)if c=='.')
        self.posts={k:tuple((x,y)for y,t in enumerate(self.terrain)for x,c in enumerate(t)if c==k)
                    for k in 'FR'}
        self.base=None
        self._task=None

    def task(self):
        if self._task is None:
            L=self.level
            length=shortest_finish(L,8*len(L.grid)*len(L.grid[0]),2)
            direct=next(d for p,d,_ in wave(L.grid,[L.start])if p==L.goal)
            s.check(length is not None and length>=direct>0,'unreachable original')
            self._task=Task(self.name,'native',L,length,direct)
        return self._task

    def altered(self,mode,a,b,fuel,health,direct=None,station=None):
        s.check(a!=b and self.terrain[a[1]][a[0]]==self.terrain[b[1]][b[0]]=='.'
                and 1<=fuel<=100 and 1<=health<=100, 'invalid task or replaced service')
        level=Level(self.name,change(self.terrain,b,'B'),a,b,fuel,health)
        if direct is None:
            direct=next(d for p,d,_ in wave(level.grid,[a])if p==b)
        if direct<=min(fuel,2*health):
            length=direct
        else:
            length=shortest_finish(level,8*len(level.grid)*len(level.grid[0]),2)
        s.check(length is not None and length>=direct>0,'infeasible derivative')
        return Task(self.name,mode,level,length,direct,station)

    def start(self,task):
        # A and B change only between passable cells. Sharing the immutable two distance
        # fields is equivalent to rebuilding Environment from scratch on each episode.
        if self.base is None:
            self.base=Environment(self.level)
        s.check(task.source==self.name, 'cross-map state')
        env=copy.copy(self.base)
        env.level=task.level
        env.reset()
        return env

    def restore(self,row):
        if row['mode']=='native':
            task=self.task()
        else:
            task=self.altered(row['mode'],tuple(row['a']),tuple(row['b']),row['fuel'],row['health'],
                              station=tuple(row['station']) if row['station'] is not None else None)
        s.check(s.pack(row)==s.pack(task.record()),'invalid task replay')
        return task

    def ring(self,center,radius):
        # Only the task constructor uses geometry. Never keep the BFS predecessor or direction.
        found=[]
        for p,d,_ in wave(self.terrain,[center]):
            if d>radius:
                break
            if d and self.terrain[p[1]][p[0]]=='.':
                found.append((d,p))
        return found

    def short(self,rng,radius,slack):
        for _ in range(12):
            end=rng.choice(self.cells)
            ring=self.ring(end,radius)
            if not ring:
                continue
            d=ring[-1][0]
            a=rng.choice([p for j,p in ring if j==d])
            return self.altered('near',a,end,min(100,d+slack),min(100,(d+slack+1)//2),d)
        return self.task()

    def service(self,rng,symbol,lead,exit_len,orientation):
        if not self.posts[symbol]:
            return None
        site=rng.choice(self.posts[symbol])
        ring=self.ring(site,max(lead,exit_len))
        ins=[p for j,p in ring if j==lead]
        outs=[p for j,p in ring if j==exit_len]
        if not ins or not outs:
            return None
        def bearing(p):
            u,v=p[0]-site[0],p[1]-site[1]
            return (round(math.atan2(v,u)*4/math.pi))%8
        rng.shuffle(outs)
        outs.sort(key=lambda p:bearing(p)!=orientation)
        rng.shuffle(ins)
        bound=lead if symbol=='F' else (lead+1)//2*2
        for a in ins[:3]:
            width=lead+exit_len
            fuel=lead if symbol=='F' else min(100,width+3)
            health=(lead+1)//2 if symbol=='R' else min(100,(width+4)//2)
            dist={p:d for d,p in self.ring(a,width)}
            for b in outs:
                if dist.get(b,0)<=bound:
                    continue
                task=self.altered(symbol,a,b,fuel,health,dist[b],site)
                s.check(task.length<=width and task.direct>bound,'service label')
                return task
        return None


class Ride:
    def __init__(self,base,task,exact=False):
        self.env=Environment(task.level) if exact else base.start(task)
        self.task=task
        self.commands=bytearray()
        self.bumps=0
        self.diagonal=0
        self.services=[]
        self.visited={self.env.position}
        self.repeats=0

    def view(self):
        return BlindView.observe(self.env.view)

    def step(self,a):
        self.env.step(MOVES[a])
        self.commands.append(48+a)
        self.diagonal+=a>=4
        self.bumps+=not self.env.moved
        if self.env.moved:
            p=self.env.position
            self.repeats+=p in self.visited
            self.visited.add(p)
            kind=self.env.view.window[1][1]
            if kind in 'FR':
                self.services.append((self.env.steps,kind))
        return self.env.status!=Status.RUNNING

    def record(self):
        env=self.env
        s.check(env.status!=Status.RUNNING and env.steps==len(self.commands)>0,'unfinished')
        win=env.status==Status.SUCCESS
        reward=1.-penalty(env.steps,self.task.length) if win else 0.
        return dict(commands=self.commands.decode('ascii'),success=win,status=env.status.name,
                    steps=env.steps,bumps=self.bumps,repeats=self.repeats,diagonal=self.diagonal,
                    refuels=env.refuels,repairs=env.repairs,services=self.services,actual_return=reward)


def replay(task,row):
    # Fresh native environment with original movement and service precedence. No policy call.
    ride=Ride(None,task,exact=True)
    for c in row['commands']:
        s.check(c in '01234567','unrecognized action')
        ride.step(int(c))
    s.check(s.pack(row)==s.pack(ride.record()),'physical replay mismatch')
    return ride.record()
