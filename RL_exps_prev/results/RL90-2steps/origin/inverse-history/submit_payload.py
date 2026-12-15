"""Prepare small immutable attachments and a hashed locator to the complete physical archive."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
from banks import HERE
def main():
    res=json.loads((HERE/"results.json").read_bytes());m=json.loads((HERE/"delivery.json").read_bytes())
    name=res["candidate"];a=res["outcomes"]["held-first"][name];b=res["outcomes"]["held-second"][name]
    ca=res["cal_reconstruction"];rk=res["cal_rank"];ab=res["ambiguity"];pa=res["parity"]
    src="inverse-origin-ledger";root=HERE.parent/"work/inverse-history/attempt-1";root.mkdir(parents=True,exist_ok=True)
    summary=f'Кандидат {name}, новая учебная сотня 1 — {a["success"]}/100 (+{a["rescued"]}/−{a["lost"]}), сотня 2 — {b["success"]}/100 (+{b["rescued"]}/−{b["lost"]}). {res["decision"]}'
    base=dict(id=src,kind="source",text="Архив поиска возможного старта, учительских абляций, физических поездок и контрпримеров.",
              refs=[],files=["delivery.json","results.json","README.md","export-check.json","seal.json","inverse_entry.py","selection.json","smoke-summary.json"],
              details=dict(locator=str(Path(m["destination"])/"delivery.json"),sha256=sha256((HERE/"delivery.json").read_bytes()).hexdigest(),
                           source_type="local-training-physical-ledger",family="inverse-origin-wave9"))
    def ex(id,text,method,scope,files):
        return dict(id=id,kind="experiment",text=text,refs=[src],files=files,details=dict(state="executed",method=method,scope=scope,
            reproduce="Команды указаны в README.md. Исходники, строки действий и контрольные суммы находятся в delivery.json.",family="inverse-origin-wave9"))
    rows=[base,ex("inverse-origin-recovery",f'На учебной cal истинные A,t сохранились в {ca["joint_covered"]}/{ca["n"]} состояниях. Обученная оценка дала точную длину {rk["t_exact"]} раз против {ca["old_t_exact"]}, точную координату {rk["origin_exact"]} против {ca["old_exact"]}.',
                "Обратный поиск по окнам с известным последним ходом и проверкой ограничений размещения станций. Физическая история скрыта от алгоритма реконструкции и используется для подсчёта ошибок.",
                "500 учебных fit, 100 cal; отдельно учтены состояния двух замороженных новых учебных банков.",
                ["cal-rank-audit.json","held-first.history.json","held-second.history.json","bank-audit.json","registration.json","reference-check.json"]),
          ex("inverse-origin-identifiability",f'{ab["with_verified_alternative"]} из {ab["snapshots"]} снимков физически воспроизведены с другой A и тем же входом контроллера. В {ab["different_parity"]} примерах изменилась чётность. Смена фазы расхода меняла допустимые действия в {pa["viable_action_set_changes"]}/{pa["steps"]} состояниях.',
             "Обратная покрывающая прогулка, проверка фактических условий генератора для альтернативного старта на той же карте и прямое исполнение обеих поездок в Environment. Отдельно сравнивались точные полнокартные значения двух фаз.",
             "Альтернативная история устанавливается конструктивно на исходной геометрии, без предположения, что wave9 сама выбрала бы её действия.",
             ["ambiguity.json","parity.json","counterexamples.py","wave9-ambiguity.json","phase-witness.json"]),
          ex("inverse-origin-physical",summary,"Одинаковые стартовые условия, штатное наблюдение без истории, терминал оригинальной среды и независимое воспроизведение.",
             "100 карт выбора и две независимые сотни train с отдельными заранее зарегистрированными seed. Центральный контроль и общая dev не открывались.",
             ["freeze.json","cal-candidates.summary.json","held-first.summary.json","held-second.summary.json","held-first.audit.json","held-second.audit.json","branch-returns.summary.json","branch-returns.audit.json","paired-witnesses.json"])]
    obj=dict(summary=summary,records=rows,next=["Сопоставить с остальными физическими подходами по зафиксированному правилу директора."])
    for rec in rows:
        for f in rec["files"]:shutil.copy2(HERE/f,root/f)
    (root/"submission.json").write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf8");print(root/"submission.json",flush=True)
if __name__=="__main__":main()
