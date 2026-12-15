"""Контроль целей и градиентов пяти алгоритмов на искусственных переходах."""
import math
import random
import sys

import numpy as np
import torch

from common import HERE, digest, event, save

sys.path.insert(0, str(HERE))
from learning import Learner


ONLINE = np.array([[.2, -.4, .7, -.6, .1, .4, -.9, .05],
                   [1.1, -.8, .4, -.2, .9, .1, .3, -.7]])
TARGET = np.array([[.3, .2, .8, -.1, 1.4, .2, -.1, 0.],
                   [-.5, .2, -.1, 1.8, .3, .1, -.8, .4]])


class Table(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = torch.nn.Parameter(torch.tensor(values, dtype=torch.float32, device="cuda"))

    def forward(self, grids, geometry, local):
        return self.values[geometry[:, 0]]


def main():
    out = HERE/"loss-audit.json"
    if out.exists():
        return
    reg = HERE/"loss-audit-registration.json"
    if not reg.exists():
        save(reg, dict(code=digest(HERE/"audit_losses.py"), learner=digest(HERE/"learning.py"),
                       matrix=digest(HERE/"matrix.json"), device="cuda", maps=[], tolerance=2e-6,
                       scope="Два синтетических состояния. Четыре перехода. Две поездки.",
                       method="Аналитические значения и градиенты Huber, REINFORCE и PPO. "
                              "Отсечение для обоих знаков преимущества. Следующее действие SARSA. "
                              "Терминальная маска и перенос возврата только внутри поездки."))
        event("C95-LOSS-QA", "Регистрация проверки loss", "Сверить пять реализаций с ручным расчётом вне учебных и оценочных карт.", reg)
    states = [(np.ones((1, 2), np.uint8), (x, 0, 1, 0, 2, 1), np.zeros(83, np.float32)) for x in (0, 1)]
    probs = np.exp(ONLINE) / np.exp(ONLINE).sum(axis=1, keepdims=True)
    # Индекс состояния, команда, следующая клетка, конец, выбранная следующая команда, награда.
    cases = [(0, 1, 1, False, 2, 0.), (1, 2, 0, True, 0, .9),
             (1, 4, 0, False, 3, 0.), (0, 3, 1, True, 0, 0.)]
    returns = [.9, .9, 0., 0.]
    ratios = [1.6, .6, 1.6, .6]
    part = [[states[s], a, reward, states[t], done, following, math.log(probs[s, a]/ratio), ret]
            for (s, a, t, done, following, reward), ratio, ret in zip(cases, ratios, returns)]
    base, scale = .5, .4
    results = {}
    for method in ("dqn", "q", "sarsa", "ppo", "reinforce"):
        learner = object.__new__(Learner)
        learner.method = method
        learner.net = Table(ONLINE)
        learner.target = Table(TARGET) if method == "dqn" else None
        loss = learner.loss(part, base, scale)
        loss.backward()
        assert loss.is_cuda and (learner.target is None or learner.target.values.grad is None)
        expected = 0.
        gradient = np.zeros_like(ONLINE)
        for (s, a, t, done, following, reward), ratio, ret in zip(cases, ratios, returns):
            if method in ("dqn", "q", "sarsa"):
                boot = TARGET[t].max() if method == "dqn" else ONLINE[t].max()
                if method == "sarsa":
                    boot = ONLINE[t, following]
                error = ONLINE[s, a] - (reward if done else reward + boot)
                expected += .5*error**2 if abs(error) <= 1 else abs(error)-.5
                gradient[s, a] += np.clip(error, -1, 1)
            else:
                advantage = (ret-base)/scale
                coefficient = -advantage
                if method == "ppo":
                    expected -= min(ratio*advantage, np.clip(ratio, .8, 1.2)*advantage)
                    clipped = (advantage > 0 and ratio > 1.2) or (advantage < 0 and ratio < .8)
                    coefficient *= 0 if clipped else ratio
                else:
                    expected -= math.log(probs[s, a])*advantage
                gradient[s] -= coefficient*probs[s]
                gradient[s, a] += coefficient
        expected /= len(part)
        gradient /= len(part)
        loss_error = abs(loss.item()-expected)
        grad_error = float(np.abs(learner.net.values.grad.cpu().numpy()-gradient).max())
        assert max(loss_error, grad_error) < 2e-6, (method, loss_error, grad_error)
        results[method] = dict(expected=float(expected), actual=loss.item(), gradient_max_error=grad_error)
    # Тот же сборщик переходов, что в серии. Подмена update позволяет прочесть готовую свежую партию.
    collector = object.__new__(Learner)
    collector.cfg, collector.method, collector.baseline = {"batch": 4}, "sarsa", 0.
    collector.rng = random.Random(95002)
    captured = []
    collector.update = lambda rows, *_: captured.extend(rows)
    for row in part:
        row[5], row[7] = -1, -1.
    collector.learn([part[:2], part[2:]])
    assert len(captured) == 4 and {id(r) for r in captured} == {id(r) for r in part}
    assert [r[5] for r in part] == [2, 0, 3, 0] and [r[7] for r in part] == returns
    save(out, dict(registration=digest(reg), device=torch.cuda.get_device_name(), losses=results,
                   next_actions=[r[5] for r in part], episodic_returns=[r[7] for r in part]))
    event("C95-LOSS-QA", "Проверка loss завершена", "Значения и градиенты всех пяти loss совпали с расчётом в пределах 0,000002. Границы поездок и заданные следующие действия SARSA подтверждены.", out)
    print(results)


if __name__ == "__main__":
    main()
