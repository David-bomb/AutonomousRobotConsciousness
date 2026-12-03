from importlib import import_module
from common import HERE, MOVES, bank, env_for, np, json, hashlib, write


def main():
    registered = json.loads((HERE / 'final-freeze.json').read_bytes())
    name = registered['candidate']
    directory = 'primary' if name == 'jointPlan' else 'selected'
    module = import_module('results.RL90-2steps.transfer.topology.' + directory + '.topology')
    default = module.load()
    explicit = module.load((module.HERE / 'weights.json').read_bytes())
    stage = HERE / 'reserved80'
    names = json.loads((stage / 'bank.json').read_bytes())['maps']
    by_name = {row['name']: row for row in bank('original')}
    for case, geometry in names:
        trip = json.loads((stage / (case + '.json')).read_bytes())['results'][name]
        later = [change for change in trip['changes'] if change[0] >= 2]
        if not later:
            continue
        correction = later[0]
        env = env_for(by_name[case])
        previous = (None, None)
        for step, action in enumerate(trip['actions'][:correction[0] + 1]):
            view = env.view
            stateful = default.scores(view)
            stateless = explicit.scores(view, previous)
            assert len(stateful) == 8 and np.array_equal(stateful, stateless)
            assert int(stateful.argmax()) == int(action)
            previous = view.fuel_distance, view.repair_distance
            env.step(MOVES[int(action)])
        assert correction[1] != correction[2]
        actual = hashlib.sha256((module.HERE / 'seal.json').read_bytes()).hexdigest()
        assert actual == registered['seal']
        write(HERE / 'selected-api.json', {'name': name, 'canonical_path': str(module.HERE), 'seal': actual, 'geometry': geometry, 'map': case, 'checked_steps': step + 1, 'correction': correction, 'all_eight_scores_equal': True})
        print(name, case, step + 1, correction)
        return
    raise ValueError('No actual altered action was available for the registered candidate.')


if __name__ == '__main__':
    main()

