"""Preserve the physical-selection and reachability receipts for the recovery study ledger."""
from prepare_wave3 import HERE,encode,put,digest
import json

def main():
    path=HERE.parent/"diplom-rl90-recovery"/"recovery-evidence"
    path.mkdir(exist_ok=True)
    names=["survey/budget-oracle-audit.json","survey/first-refuel-oracle-audit.json","wave53-decision.json",
           "wave53-transfer-replay.json","origin-selection/fit.json","origin-selection/selection.json","origin-selection/audit.json",
           "origin-selection-trips.zip","survey/mixed-worlds-audit.json","survey/mixed-budget-fit.json","survey/station-capacity-audit.json",
           "survey/station-wait-witness.json","survey/capacity-worlds-audit.json","survey/first-capacity-audit.json",
           "survey/depth-first-audit.json","terminal-confirmation/capacity-policy/selection.json","parallel-bank-audit.json"]
    files={name:{"sha256":digest(HERE/name),"bytes":(HERE/name).stat().st_size} for name in names}
    evidence=path/"receipts.json";put(evidence,encode(dict(study_root=str(HERE),files=files)))
    rel="projects/diplom-rl90/"
    records=[
      dict(id="recovery-physical-evidence",kind="experiment",text="Восстановление исходной позиции дало 514 против 512 финишей на 600 учебных картах, затем 174 против 175 на 200 отложенных картах. Политика первого контакта дала 328 против 331 на четырёх дополнительных сотнях; общий dev 86 против 88.",
           refs=[],files=["receipts.json"],details=dict(state="executed",method="Парная физическая поездка каждого замороженного варианта от A; объединение только побайтно одинаковых последовательностей действий на одной карте при независимом повторе.",
           reproduce="python -B "+rel+"audit_origin_selection.py; python -B "+rel+"audit_contact_transfer.py")),
      dict(id="recovery-capacity-evidence",kind="experiment",text="В 98 учебных критических состояниях выбор по гипотетическим полным цепочкам устранил 35 ошибочных действий без новых потерь на 98 сопоставленных успешных состояниях. Три финалиста получили 85 против 87 в полных поездках следующей сотни подбора.",
           refs=[],files=["receipts.json"],details=dict(state="executed",method="Сведение чередующегося расхода и обслуживания к минимальным остаткам на станциях. Перебор мелких графов отдельно от основной реализации. Две фазы и независимые пары показаний в каждой гипотезе. Затем физический отбор.",
           reproduce="python -B "+rel+"audit_station_capacity.py; python -B "+rel+"audit_capacity_worlds.py; python -B "+rel+"run_policy_series.py capacity-policy")),
      dict(id="recovery-resolution",kind="decision",text="Сохранить зарегистрированный результат девятой волны 86/88/84. Продолжить подбор на новых геометриях и сравнение истинно совместимых со штатными показаниями карт. Цель 90 на каждой из I–III открыта.",
           refs=["recovery-physical-evidence","recovery-capacity-evidence"],files=[],details={})]
    put(path/"submission.json",encode(dict(summary="Завершён пакет воспроизводимых испытаний переноса и независимых проверок физики. Условия выхода на исходные сотни не выполнены.",
         records=records,next=["Продолжить отдельные физические испытания обученных совместных моделей и сертификатов необратимости."])))
    print(path/"submission.json",flush=True)

if __name__=="__main__":main()
