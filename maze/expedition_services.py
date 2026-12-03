"""Посильная поездка за границу обследованной области с возможным обслуживанием."""
from functools import lru_cache

import numpy as np

from .compatible_loops import layout
from .corridor_departure import CorridorGates, corridor_samples, corridor_tree
from .feasible_windows import first_hits
from .frontier_reserve import _lengths
from .planning_resources import goal_requirements
from .route_witness import geometry


@lru_cache(maxsize=32)
def expedition_models(memory, goal, gates, outside):
    width = len(memory[0])
    indices = {y*width+x: j for j,(x,y) in enumerate(gates)}
    boundary = sum(1 << i for i in indices)
    shifts, _ = geometry(width, len(memory))
    worlds = corridor_samples(memory, goal, corridor_tree)
    offers = []
    for mask in worlds:
        model = layout(memory, goal, mask)
        # Удалённый сервис должен открывать дорогу к цели без необходимости
        # вновь вернуться на исходную базу. Иначе его обнаружение не даёт продвижения.
        keep = [j for j,(_, i) in enumerate(model.sites) if (i%width,i//width) in outside]
        keep.append(len(model.sites)-1)
        sites = [model.sites[j] for j in keep]
        needs = goal_requirements(sites, model.fields[keep])
        legs = np.full((len(sites),len(gates)), 101, dtype=int)
        for j,(_, source) in enumerate(sites):
            for i,d in first_hits(mask, source, boundary, shifts, 100).items():
                legs[j,indices[i]] = d
        offers.append((model, legs, needs))
    return offers


class OnwardServices(CorridorGates):
    condition_readings = False

    def plan_gate(self, view, goal, gates, stops):
        known = _lengths(view.memory, view.position)
        outside = tuple(p for p,_ in stops if p not in known)
        if not outside:
            return super().plan_gate(view, goal, gates, stops)
        models = expedition_models(view.memory, goal, gates, outside)
        if not models:
            return super().plan_gate(view, goal, gates, stops)
        width = len(view.memory[0])
        origin = view.position[1]*width+view.position[0]
        remote = [kind for p,kind in stops if p in outside]
        readings = view.fuel_distance, view.repair_distance
        legs = np.asarray([entry[1] for entry in models])
        needs = np.asarray([entry[2] for entry in models])
        weights = np.ones(len(models))
        if self.condition_readings:
            for i,(model,_,_) in enumerate(models):
                error = sum(abs(min(model.fields[j,origin] for j,(k,_) in enumerate(model.sites) if k == kind) - actual)
                            for kind,actual in zip("FR",readings) if actual is not None)
                weights[i] = 1/(1+error)**2
        best = None
        for gate, move, (fuel,health), total, leg in self.arrivals_at_gates(view, gates, stops):
            d = legs[:,:,gates.index(gate)]
            direct = d[:,-1] <= min(fuel,health)
            feasible = direct.copy()
            for j,kind in enumerate(remote):
                distance = d[:,j]
                other = health if kind == "F" else fuel
                required = needs[np.arange(len(models)), j, (health-distance) % 2]
                feasible |= (distance <= min(fuel,health)) & (other-distance >= required)
            rank = weights @ feasible, weights @ direct, -total, -leg
            if rank[0] and (best is None or rank > best[0]):
                best = rank, move
        return best[1] if best else super().plan_gate(view, goal, gates, stops)


class MeasuredOnward(OnwardServices):
    condition_readings = True
