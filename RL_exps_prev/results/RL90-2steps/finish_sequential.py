"""Preserve measured return trees, fitted targets and their separate physical selection in the Lab ledger."""
import json
from prepare_wave3 import HERE,SURVEY,digest,encode,put


def main():
    folder=HERE.parent/"diplom-rl90-sequential/terminal-trees";folder.mkdir(exist_ok=True)
    paths=("sequential-returns-plan.json","sequential-physics-menu.json","survey/sequential-returns-800.json",
           "survey/sequential-returns-1600.json","sequential-returns-1600.zip","survey/sequential-returns-fit.json",
           "survey/sequential-heads.npz","terminal-confirmation/sequential-returns/selection.json",
           "terminal-confirmation/sequential-returns/independent-replay.json","sequential-returns-selection-trips.zip")
    receipt=folder/"receipts.json";put(receipt,encode({n:digest(HERE/n) for n in paths}))
    base=json.loads((SURVEY/"sequential-returns-1600.json").read_bytes())
    assert base["stats"]["maps"]==1600 and base["stats"]["any_rescue"]==68
    choice=json.loads((HERE/"terminal-confirmation/sequential-returns/selection.json").read_bytes())
    assert choice["winner"] is None
    def record(tag,summary,method,entry):
        return dict(id=tag,kind="experiment",text=summary,refs=[],files=["receipts.json"],
                    details=dict(method=method,reproduce=entry,state="executed"))
    records=[record("measured-multistep-returns","На 1600 учебных стартах W9 достигла B 1340 раз. При одном из трёх предложенных ранних изменений можно добавить 59 финишей, ещё пять карт требуют двух изменений и четыре трёх. Оптимистический максимум внутри данных деревьев 1408/1600. Изменения могут также потерять финиш на 66 картах.",
                    "Ветви из одинакового реального префикса доиграны с физическими ресурсами до терминального исхода. Независимо воспроизведены 2177323 шага 3625 листьев.","sequential_returns.py 1600"),
             record("physical-stationary-heads","На 229 отложенных деревьях при пороге 0,5 получено 190, 188 и 189 успехов у трёх вариантов при 187 у W9. На отдельной сотне полного автономного выбора финалисты дали 86, 85 и 86 против 87.",
                    "Обучены оценки одиночного изменения, лучшего полного продолжения и продолжения моделью с четырьмя геометрически раздельными группами. На физических стартах фиксированные модели сами выбирали каждое действие по штатному входу.","fit_sequential_returns.py, run_policy_series.py sequential-returns, audit_selected_trips.py sequential-returns"),
             dict(id="sequential-decision",kind="decision",text="Ни одна модель не прошла условие подбора для двух дополнительных сотен. Исходный контроль 86/88/84 сохраняется. Следующий отдельный опыт проверяет прогнозируемые по публичной топологии движения в тупиковые ветви.",
                  refs=["measured-multistep-returns","physical-stationary-heads"],files=[],details={})]
    put(folder/"submission.json",encode(dict(records=records,summary="Проверены последовательные ранние действия и три обучающие цели. Подбор по полным поездкам показал отсутствие улучшения.",
                                             next=["Измерить и проверить другие физически осмысленные направления действий, включая обязательный возврат из ветви к сервисам."])))


if __name__=="__main__":main()
