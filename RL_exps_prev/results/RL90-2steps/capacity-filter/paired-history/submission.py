"""Verify both published copies, then materialize the independent Lab evidence records."""
from pathlib import Path
from zipfile import ZipFile
import importlib, json, shutil
from pair_common import HERE, RUN, env, step, sha, read, write

def main():
    release=HERE/"release"; target=RUN/"capacity-filter/paired-history"
    work=HERE.parent/"work/paired-history/attempt-1";work.mkdir(exist_ok=True,parents=True)
    manifest=read(release/"manifest.json")
    for name,expected in manifest["files"].items():
        assert sha(target/name)==sha(release/name)==expected,name
    for name in ("manifest.json","complete.zip"):assert sha(target/name)==sha(release/name)
    for dest in (target,release):
        for name in ("raw.zip","inputs.zip","components.zip","complete.zip"):
            with ZipFile(dest/name) as z:assert z.testzip() is None
    module=importlib.import_module("results.RL90-2steps.capacity-filter.paired-history.paired")
    assert Path(module.__file__).resolve()==(target/"paired.py").resolve()
    row=next(z for z in map(json.loads,(target/"hold-1.jsonl").read_bytes().splitlines()) if z["name"].endswith("H3-10"))
    with ZipFile(target/"raw.zip") as z:
        record=json.loads(z.read("trips-hold-1/"+row["name"]+".json"))
    route=record["routes"][record["chosen"]["policy"]];assert route["interventions"]
    model=module.load();e=env(row);previous=(None,None)
    for ch in route["actions"][:16]:
        q=model.scores(e.view);explicit=model.scores(e.view,previous)
        assert (q==explicit).all() and int(q.argmax())==int(ch)
        previous=step(e,int(ch))
    write(work/"publication.json",dict(copies=[str(release),str(target)],matched=len(manifest["files"])+2,
          complete_sha=sha(target/"complete.zip"),raw_sha=sha(target/"raw.zip"),inputs_sha=sha(target/"inputs.zip"),
          components_sha=sha(target/"components.zip"),verification="4 CRC checks at each of 2 locations",
          deployment=str(module.__file__),real_map=row["name"],steps=16,interventions=route["interventions"]))
    s=read(target/"causal-result.json");sc=s["cohorts"]["applicable"];a=read(target/"audit.json")["counts"]
    summary="Одна публичная альтернатива capacity, одна общая граница 0,10 и три оценки мира. На двух свежих внутренних сотнях первичная проверка прошлого W9 дала 85/100 и 83/100 против 83/100 и 83/100 W9. Два спасения, ноль потерь, три изменённых маршрута. Без истории 164/200, при произвольном сканировании 167/200. Рубеж +4/200 не достигнут."
    source=dict(id="source-paired-capacity-v1",kind="source",text="Две сверенные копии исходников и зависимостей, трёх банков, полных маршрутов, обычных наблюдений, принятых и отклонённых предложений.",
        refs=[],files=["publication.json","plan.md","freeze.json","manifest.json","banks.json"],
        details=dict(source_type="local_artifact",locator=str(target/"complete.zip"),family="w9-capacity-paired-history",
            sha256=sha(target/"complete.zip"),scope="Учебные события и отдельные свежие внутренние карты при периоде расхода исправности 2."))
    def ex(name,text,files,method,reproduce,scope):
        return dict(id=name,kind="experiment",text=text,files=files,refs=[source["id"]],
                    details=dict(state="executed",method=method,reproduce=reproduce,scope=scope))
    records=[source,
        ex("experiment-paired-proposal-v1","На 912 из 912 обычных учебных входов получены исходные решения и исходные альтернативы. Из 129 применимых предложений основная оценка приняла 42, среди них 12 спасений и три потери.",
            ["proposal-audit.json","registration.json"],"Повтор исходной capacity_causal.candidate и равные предложенные миры для трёх рычагов фильтрации, порог строго >0,10.",
            "В рабочей копии извлечь inputs.zip, выполнить proposal_audit.py и проверить зафиксированный SHA.",
            "912 разрешённых вмешательств на 632 учебных геометриях. Критерии фиксированы до появления новых исходов."),
        ex("experiment-paired-autonomous-v1",summary,
            ["hold-1-result.json","hold-2-result.json","comparison.json","changed-trips.json","api-audit.json","audit.json"],
            f"Поездки из A до реального терминального исхода. Две независимые проверки дали согласие с сохранёнными действиями. Всего по трём банкам отдельно пересчитано {a['native_actions']} ходов.",
            "Из чистой рабочей копии выполнить physical.py hold-1, physical.py hold-2, verify_api.py, затем после causal.py выполнить audit.py и compare.py.",
            "200 различных новых карт, по 25 в каждом уровне каждой сотни. Родные запасы. Официальные наборы I–III исключены."),
        ex("experiment-paired-one-action-v1",f"На дополнительной сотне проведено {s['stats']['forced_episodes']} фактических сравнений одиночной альтернативы с продолжением W9. В области фильтра {sc['events']} пар, первичный метод одобрил {sc['policy/accepted']}, среди них {sc['policy/rescue']} спасений и {sc['policy/loss']} потерь.",
            ["causal-result.json"],"К каждой подходящей паре восстанавливался родной префикс W9, одно действие менялось на исходное предложение и дальнейшие действия вновь определяла W9.",
            "Выполнить causal.py и audit.py. Признак source_rule помечает исходный способ отбора событий.",
            "Третья отдельная внутренняя сотня 893348103, причинная диагностика без выбора параметров.")]
    for r in records:
        for name in r["files"]:
            if name!="publication.json":shutil.copy2(release/name,work/name)
    write(work/"submission.json",dict(summary=summary,records=records,next=["Передать директору полные парные результаты и результат зарегистрированного критерия."]))
    print(summary,flush=True)
if __name__=="__main__":main()
