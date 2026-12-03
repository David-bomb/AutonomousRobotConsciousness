from common import HERE, MOVES, bank, env_for, np, write
from topology import conditional, engine, FLOAT


def main():
    controls = [('joint.dll', 'rebuild-check/joint-rebuilt.dll'), ('probe.dll', 'rebuild-check/probe-rebuilt.dll')]
    rows = bank('original')[:12]
    out = {k: {'observations': 0, 'matching_values': 0, 'maximum_error': 0.0} for k, _ in controls}
    for row in rows:
        env = env_for(row)
        prev = (None, None)
        for t in range(3):
            view = env.view
            for original, rebuilt in controls:
                values = []
                for name in (original, rebuilt):
                    sample = conditional(view, prev, native=name)
                    if sample is None:
                        values.append(None)
                        continue
                    mask, posterior, info = sample
                    parts = [mask.ravel(), posterior.ravel(), info.ravel()]
                    if original == 'probe.dll':
                        extra = np.empty((3, 8, 7))
                        lib = engine('maps.bin', name)
                        lib.probe_readout.argtypes = [FLOAT]
                        lib.probe_readout(extra)
                        parts.append(extra.ravel())
                    values.append(np.concatenate(parts))
                a, b = values
                assert (a is None) == (b is None)
                if a is None:
                    continue
                error = float(np.abs(a-b).max())
                assert error < 1e-10, (original, row['name'], t, error)
                out[original]['observations'] += 1
                out[original]['matching_values'] += len(a)
                out[original]['maximum_error'] = max(out[original]['maximum_error'], error)
            from maze.grid import destination
            legal = [m for m in MOVES if destination(view.window, (1,1), m) is not None]
            if not legal:
                break
            prev = view.fuel_distance, view.repair_distance
            env.step(legal[t % len(legal)])
    write(HERE/'rebuild-audit.json', out)
    print(out)


if __name__ == '__main__':
    main()
