"""Дискретные автоматы, планирующие в ходах при расходе исправности через ход."""
from importlib import import_module

from .planning_resources import TwoStepView


STRATEGIES = {
    "necessary-return": ("necessary_visit", "NecessaryReturn"),
    "conditional-probe": ("conditional_standby", "ConditionalProbe"),
    "conditional-standby": ("conditional_standby", "ConditionalStandby"),
    "standby-exploration": ("standby_exploration", "StandbyExploration"),
    "unseen-return": ("unseen_approach", "UnseenReturn"),
    "visible-standby": ("standby_exploration", "VisibleStandby"),
    "confirmed-supply": ("mandatory_supply", "ConfirmedSupply"),
}

# Состав архивного сравнения E-0010 закреплён отдельно.
ALL_STRATEGIES = {**STRATEGIES, "junction-spare": ("search_reserve", "JunctionSpare")}


class TwoStepController:
    def __init__(self, strategy):
        self.strategy = strategy
        self.phase = 0

    @property
    def activity(self):
        return self.strategy.activity

    def choose(self, view):
        # Одно решение на попытку движения, включая столкновение. Начало
        # эпизода видно по отсутствию предыдущей команды.
        self.phase = 0 if view.last_move is None else 1 - self.phase
        budget = 2 * view.health - self.phase
        return self.strategy.choose(TwoStepView(**(vars(view) | {"health": budget})))


def two_step_controller(name):
    module, cls = ALL_STRATEGIES[name]
    return TwoStepController(getattr(import_module("." + module, __package__), cls)())
