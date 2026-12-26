from common import *
from importlib import import_module
from maze.grid import locations

def main():
    rows = bank('large')
    T = import_module('results.RL-2steps.shared.teacher').Teacher
    seed = np.random.default_rng(928724)
    indexes = set(map(int, seed.choice(8000, 52, replace=False)))
    comparison = []
    for i in sorted(indexes):
        f = HERE / 'site8000' / f'block-{i // 160 * 160:04d}.npz'
        with np.load(f) as z:
            where = z['ids'] == i
            states = z['measure'][where]
            times = z['t'][where]
            labels = z['labels'][where]
        env = env_for(rows[i])
        tutor = T(env.level)
        sites = [p for k in 'FRB' for p in locations(env.level.grid, k)]
        w = len(env.level.grid[0])
        count = 0
        for data, t, truth in zip(states, times, labels):
            loc, fuel, health, dF, dR, *registered = map(int, data)
            p = (loc % w, loc // w)
            t = int(t)
            assert (tutor.distances[0][p], tutor.distances[1][p]) == (dF, dR)
            first = []
            for j, target in enumerate(sites):
                res = []
                for parity in (0, 1):
                    d = tutor.legs[target].get((p, parity), 10 ** 8)
                    if d > min(fuel, 2 * health - t % 2):
                        continue
                    nf = 100 if j < 2 else fuel - d
                    nh = 100 if j in (2, 3) else health - (t % 2 + d) // 2
                    if j < 4 and min(nf, nh) <= 0:
                        continue
                    res.append(d + tutor.remaining(target, nf, nh, t + d))
                first.append(min([16000] + res))
            assert first == registered, (rows[i]['name'], p, t, registered, first)
            best = np.asarray(first) == min(first) if min(first) < 16000 else np.zeros(5, bool)
            assert np.array_equal(best, truth[:, 3] > 0)
            count += 1
        comparison.append([rows[i]['name'], rows[i]['geometry'], count])
    write(HERE / 'teacher-audit.json', {'maps': len(comparison), 'observations': sum((c for _, _, c in comparison)), 'source': 'Independent period-two Teacher.legs and Teacher.remaining in results/RL-2steps/shared/teacher.py matched every first-service and direct route distance and all nearest readings', 'seed': 928724, 'cases': comparison})
    print(len(comparison), sum((c for _, _, c in comparison)))
if __name__ == '__main__':
    main()
