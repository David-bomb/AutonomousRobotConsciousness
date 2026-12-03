"""Prepare the research protocol records and immutable small attachments."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
HERE=Path(__file__).resolve().parent

def main():
    results=json.loads((HERE/"results.json").read_bytes());raw=results["raw"]
    fresh=results["final"]["fresh_train"];dev=results["final"]["dev"];f=results["candidate"]
    src="single-service-source-v1";branches="single-service-branch-returns-v1";ceil="single-service-ceiling-v1";test="single-service-frozen-v1"
    dest=HERE.parent/"work/single-service/attempt-1";dest.mkdir(parents=True,exist_ok=True)
    def ex(rid,text,method,scope,files):
        return dict(id=rid,kind="experiment",text=text,refs=[src],files=files,
                    details=dict(state="executed",method=method,scope=scope,reproduce="См. README.md и хеши в delivery.json.",family="single-service-physical"))
    manifest=HERE/"delivery.json";meta=json.loads(manifest.read_bytes());ds=meta["destination"]
    counts=f"После первой станции сохранены {raw['wave4']['actions']} физических ответвлений с последующей wave4, {raw['teacher']['actions']} ветвей с учебным продолжением при критическом остатке и {raw['goal']['actions']} ветвей маршрута к B после F."
    outcome=f"Заморожена {f}. На свежей сотне sequence/train {fresh[1]} против {fresh[0]} (+{fresh[2]}/−{fresh[3]}), на общем dev {dev[1]} против {dev[0]} (+{dev[2]}/−{dev[3]}). {results['transfer']}"
    records=[dict(id=src,kind="source",text="Пакет физической контрфактической проверки после одной станции, включая отрицательные результаты.",refs=[],
                  files=["delivery.json","README.md","results.json"],details=dict(locator=str(Path(ds)/"delivery.json"),
                  sha256=sha256(manifest.read_bytes()).hexdigest(),source_type="local-physical-ledger",family="single-service-physical")),
             ex(branches,counts,"Из общей физической копии взято альтернативное легальное действие. Сохранена последовательность до штатного терминального статуса. Отдельно воспроизведены полные поездки физических стратегий от одной общей первой станции.",
                "Учебный эксперимент с исходными и усиленными по риску префиксами. Частота не оценивает распределение стандартного старта.",
                ["fit-branches.audit.json","teacher-branches.audit.json","goal-branches.audit.json","station-options.summary.json","station-goal.summary.json","proof-audit.json","contact-fit.json"]),
             ex(ceil,"После ровно одной станции 10 из 16 отказов fit уже физически неразрешимы на первом контакте. Все шесть разрешимых начинались с ремонта при запасе топлива 0–1 ход сверх пути до F. Маршрут без R существовал на 46/105 первых F fit и 26/56 pick. Все 72 поездки wave4 уже довела до финиша.",
                "Реконструкция фактического первого контакта. Кратчайшие пути между сервисами с расходом топлива и исправности, независимая проверка поклеточным поиском.",
                "Ровно одна станция к окончанию эпизода wave4 на 200 fit и 100 pick.",
                ["first-service-oracle.json","ceiling-crosscheck.json","one-kind-check.json","ceiling.py","ceiling_check.py","one_kind_check.py"]),
             ex(test,outcome,"До использования общего dev запечатаны программа и единственный набор весов. Обе политики стартовали на одинаковых исходных картах и двигались до реального терминального статуса с предыдущими показаниями.",
                "100 заранее зарезервированных sequence/train и 100 общего dev, без исторических I–III.",
                ["registration.json","freeze.json","weights.json","single_service_policy.py","sealed-seq2.summary.json","sealed-dev.summary.json","sealed-seq2.phase.json","sealed-dev.phase.json","discordant.json"])]
    obj=dict(summary=outcome,records=records,next=["Результаты относятся к данному модулю после первой станции. Решение о центральной проверке на I–III принимает директор."])
    for rec in records:
        for file in rec["files"]:shutil.copy2(HERE/file,dest/file)
    (dest/"submission.json").write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf8")
    print(dest/"submission.json")
if __name__=="__main__":main()
