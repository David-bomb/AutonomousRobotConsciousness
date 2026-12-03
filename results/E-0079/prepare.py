import argparse
from hashlib import sha256
import numpy as np

from common import BASE, HERE, PINS, ROLES, RUN, TRAIN, Portfolio, checked, dump, read, rows, sha, start, torch
from policy_impl import station_features


def geometry(grid):
    wall = np.array([[c=="#" for c in row] for row in grid], dtype=np.uint8)
    if wall.any():
        yy, xx = np.where(wall)
        wall = wall[yy.min():yy.max()+1, xx.min():xx.max()+1]
    forms = [mat.shape[0].to_bytes(4,"big") + mat.shape[1].to_bytes(4,"big") + mat.tobytes()
             for turns in range(4) for rot in [np.rot90(wall, turns)] for mat in [rot, rot[:, ::-1]]]
    return sha256(min(forms)).hexdigest()


def lock(out):
    for p in PINS:
        checked(p)
    root = HERE.parent / "E-0041"
    for copy, origin in (("service_expert.py", "policy_impl.py"), ("guard_base.py", "guard_base.py"),
                         ("direction_base.py", "direction_base.py"), ("route_base.py", "route_base.py")):
        assert sha(HERE/copy) == sha(root/origin)
    roles = read(ROLES)
    data = rows(TRAIN)
    roles_by_name = {r["name"]:r["family"] for r in data}
    assert len(roles_by_name) == len(data)
    panels = {}
    for previous, name, size in (("fit","rl",80), ("tune","selector",10), ("held","held",10)):
        blocks = []
        for fam in sorted(set(roles_by_name.values())):
            eligible = [n for n in roles[previous] if roles_by_name[n] == fam]
            eligible.sort(key=lambda n:sha256(("79001/"+n).encode()).digest())
            assert len(eligible) >= size
            blocks.extend(eligible[:size])
        panels[name] = blocks
    flat = sum(panels.values(), [])
    assert len(flat) == len(set(flat)) == 1000
    names = set(flat)
    fingerprints = {r["name"]:geometry(r["grid"]) for r in data if r["name"] in names}
    assert len(set(fingerprints.values())) == 1000
    dump(out/"geometry.json", fingerprints)
    overlap = {name:{k:len(set(ids).intersection(roles[k])) for k in ("fit","tune","held")}
               for name,ids in panels.items()}
    dump(out/"split.json", panels)
    net = Portfolio()
    net.source.load_state_dict(torch.load(BASE, map_location="cpu", weights_only=True))
    assert not torch.equal(net.members[0].net[0].weight, net.members[1].net[0].weight)
    torch.save(net.state_dict(), out/"initial.pt")
    dump(out/"manifest.json", dict(split=sha(out/"split.json"), initial=sha(out/"initial.pt"),
         geometry=sha(out/"geometry.json"), E41_roles=overlap,
         selection="E41 roles first, SHA256 79001/name order within family second",
         E41_usage="Y02T fits fit, selects by tune; Y05 RL draws from fit. Earlier shared G05 has its own training history."))


def math_check(out):
    p, q = .3, .6
    terms = []
    for i in (0,1):
        for j in (0,1):
            w = (p if i else 1-p)*(q if j else 1-q)
            terms.append(dict(pair=[i,j], prob=w, success=max(i,j),
                              joint_A=(1-j)*(i-.5)*(i-p), joint_B=(1-i)*(j-.5)*(j-q),
                              own_A=(i-.5)*(i-p), own_B=(j-.5)*(j-q)))
    means = {k:sum(r["prob"]*r[k] for r in terms) for k in ("success","joint_A","joint_B","own_A","own_B")}
    expected = [1-(1-p)*(1-q), p*(1-p)*(1-q), q*(1-q)*(1-p), p*(1-p), q*(1-q)]
    assert all(abs(emp-v)<1e-12 for emp,v in zip(means.values(),expected))
    common_draw = max(p,q)
    assert common_draw != means["success"]
    wrong = [sum(w*(1-j)*(i-.5)*(i-p) for i,j,w in [(1,1,p),(0,1,q-p),(0,0,1-q)]),
             sum(w*(1-i)*(j-.5)*(j-q) for i,j,w in [(1,1,p),(0,1,q-p),(0,0,1-q)])]
    np.testing.assert_allclose(wrong, [.06,.18], atol=1e-12)
    for before, after in [(("F?F","???"),("F#F","...")), (("???","?R?"),(".#.","#R.")),
                          (("...",".?."),("###","..."))]:
        np.testing.assert_array_equal(station_features(before,(2,1)),station_features(after,(2,1)))
    dump(out/"result.json", dict(terms=terms, means=means, analytic=expected, same_noise_coverage=common_draw,
         common_noise_actual_gradient=[0.,q*(1-q)], common_noise_wrong_estimator=wrong,
         invariant_feature_cases=3, identical_selector_features={"outcomes":[[1,0],[0,1]],"oracle":1., "one_member":.5}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase",choices=["CP-LOCK","CP-MATH"])
    args = cli.parse_args()
    (lock if args.phase == "CP-LOCK" else math_check)(start(args.phase))
