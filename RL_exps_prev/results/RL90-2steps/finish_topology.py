"""Link independently checked physical and ambiguity results to the formal Lab study."""
from prepare_wave3 import HERE,digest,encode,put


def main():
    target=HERE.parent/"diplom-rl90-topology/simultaneous-ranges";target.mkdir(exist_ok=True)
    sections={
        "geometry":["survey/generator-bounds-audit.json","survey/connected-witness-examples-full.json","survey/connected-witness-example.png",
                    "survey/paired-exploration-independent.json","survey/paired-probe-returns-audit.json"],
        "physical":["terminal-confirmation/observable-lookahead/independent-replay.json","terminal-confirmation/capacity-causal/decision.json",
                    "terminal-confirmation/capacity-causal/independent-replay.json","terminal-confirmation/early-probe/decision.json",
                    "terminal-confirmation/early-probe/independent-replay.json","survey/connected-exchanges-decision.json","survey/second-loss-audit.json"],
        "density":["survey/dfs-probability-audit.json","survey/density-ratios-held-public.json","survey/density-causal-audit.json"],
    }
    evidence=target/"receipts.json"
    put(evidence,encode({group:{n:digest(HERE/n) for n in files} for group,files in sections.items()}))
    def report(tag,text,method,reproduce):
        return dict(id=tag,kind="experiment",text=text,refs=[],files=[evidence.name],
                    details=dict(state="executed",method=method,reproduce=reproduce))
    records=[
        report("topology-ambiguity","Две пары совместимых учебных миров требуют противоположных первых ходов даже при учёте столкновений и снятии лимита. На 21 из 29 специально подобранных пар есть общая стратегия от старта. Восемь пар допускают доказательство невозможности такого маршрута.",
               "Для каждой карты отдельно проверены физические запасы и полная история до расхождения. Варианты общих действий исследовались, пока различие в штатном наблюдении не разрешало выбрать разные продолжения.",
               "audit_connect_witness.py, audit_paired_exploration.py"),
        report("topology-cold","Учёт решений в следующих восьми наблюдениях дал 86 против 87 на сотне выбора. Обучение по фактической награде одной поправки дало 87/79 против 87/79 на двух свежих сотнях. Обучение по ранним пробам дало 87/77 против 88/79.",
               "Сравнивались полные поездки на одних и тех же стартах. После заморозки направления на каждом ходу зависели от штатной памяти и двух предыдущих показаний. Второй симулятор независимо повторил физические действия.",
               "audit_selected_trips.py observable-lookahead, capacity-causal, early-probe"),
        report("topology-density","На 402 отложенных положениях среднеквадратичная ошибка вероятности сохранения пути снизилась с 0,10349 до 0,09016. На 1076 иных учебных парах различение реальных спасений и потерь по прогнозируемому улучшению снизилось с AUC 0,606 до 0,591.",
               "Отложенная действительная карта удаляется до расчёта весов. Физические продолжения на ином банке измеряют терминальную награду. Проверка полной самостоятельной политики оформляется отдельно.",
               "recheck_density_held.py, density_causal_check.py"),
        dict(id="topology-decision",kind="decision",text="Сохранить W9 с 86/88/84. Продолжить проверку последовательных физических решений и перенос модели с весами скрытых карт. Порог 90 на каждой сотне остаётся открытым.",
             refs=["topology-ambiguity","topology-cold","topology-density"],files=[],details={})]
    put(target/"submission.json",encode(dict(records=records,summary="Завершена проверка совместимости показаний и границ раннего выбора. Получены физические доказательства, полные поездки и два отрицательных испытания переноса.",
                                                 next=["Обучение по последовательным развилкам и оценка замороженных вариантов на новых независимых геометриях."])))


if __name__=="__main__":main()
