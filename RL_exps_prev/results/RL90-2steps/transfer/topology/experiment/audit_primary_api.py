from common import *
from maze.memory import CellMemory
from maze.interface import Observation
from maze.grid import wave, locations, cell
from importlib import import_module

def main():
    mod = import_module('results.RL90-2steps.transfer.topology.primary.topology')
    ctrl = mod.load()
    internal = mod.load()
    directory = HERE / 'api-check'
    directory.mkdir(exist_ok=True)
    by = {r['name']: r for r in bank('sequence')}
    registered = []
    for stage in ['sequence-primary100', 'sequence-primary-next100']:
        folder = HERE / stage
        maps = json.loads((folder / 'bank.json').read_bytes())['maps']
        for ix, (name, geo) in enumerate(maps):
            path = directory / (name + '.json')
            if path.exists():
                registered.append(json.loads(path.read_bytes()))
                continue
            r = by[name]
            g = tuple((row.replace('A', '.') for row in r['grid']))
            A = next(((x, y) for y, line in enumerate(r['grid']) for x, c in enumerate(line) if c == 'A'))
            B = locations(g, 'B')[0]
            sites = {p: k for k in 'FR' for p in locations(g, k)}
            ds = [{p: d for p, d, _ in wave(g, locations(g, k))} for k in 'FR']
            md = CellMemory(len(g[0]), len(g), sites)
            trip = json.loads((folder / (name + '.json')).read_bytes())['results']['jointPlan']
            actions = trip['actions']
            end = trip['first'][0] if trip['first'] else len(actions)
            p = A
            pair = (None, None)
            move = None
            ordinary = ix < 8
            internal.reset()
            for t in range(end):
                x, y = p
                win = tuple((''.join((cell(g, x + i, y + j) for i in (-1, 0, 1))) for j in (-1, 0, 1)))
                mem = md.update(p, win)
                vals = tuple((d[p] for d in ds))
                v = Observation(mem, win, p, B[0] - x, B[1] - y, *vals, r['fuel'] - t, r['health'] - t // 2, move, True if t else None)
                q = ctrl.scores(v, pair)
                expected = int(actions[t])
                assert len(q) == 8 and int(q.argmax()) == expected, (name, t, expected, q)
                if ordinary:
                    assert int(internal.scores(v).argmax()) == expected
                move = MOVES[expected]
                dx, dy = move.value
                p = (x + dx, y + dy)
                pair = vals
            info = {'name': name, 'geometry': geo, 'stage': stage, 'explicit_pair': end, 'stateful': end if ordinary else 0}
            write(path, info)
            registered.append(info)
    out = {'maps': len(registered), 'explicit_pair': sum((x['explicit_pair'] for x in registered)), 'stateful': sum((x['stateful'] for x in registered)), 'seal': hashlib.sha256((mod.HERE / 'seal.json').read_bytes()).hexdigest(), 'published_path': str(mod.HERE), 'cases': registered}
    write(HERE / 'api-audit.json', out)
    print(out['maps'], out['explicit_pair'], out['stateful'])
if __name__ == '__main__':
    main()
