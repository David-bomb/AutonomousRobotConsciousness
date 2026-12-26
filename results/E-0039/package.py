"""Freeze primary-material locators and portable attachments for the lab ledger."""
import json
from pathlib import Path
import shutil
import zipfile
import csv
from analyze import checked_updates,dev_report,training_report
from common import HERE, RUNS, read, save, sha


def checked_manifest(r):
    if {k:v for k,v in r.items() if k!="train"}!=dev_report():
        raise ValueError("Report differs from the verified dev results")
    phases=checked_updates()
    training,curves=training_report(phases)
    if r["train"]!=training:
        raise ValueError("Training report differs from the recorded episodes")
    with (HERE/"train-curve.csv").open(encoding="utf-8-sig",newline="") as file:
        rows=list(csv.DictReader(file))
    if rows!=[{k:str(v) for k,v in row.items()} for row in curves]:
        raise ValueError("Training curve differs from recorded updates")
    manifest={f"runs/{phase}/u-{m['update']:04}":{k:m[k+"_sha256"] for k in ("episodes","actor","resume")}
              for phase,updates in phases.items() for m in updates}
    archive=HERE/"archive-manifest.json"
    if archive.exists() and read(archive)["updates"]!=manifest:
        raise ValueError("Archived training artifacts changed")
    return manifest


def main():
    work = Path.cwd()/"projects/blind-navigation-native-rl/work/ppo/attempt-1"
    r = read(HERE/"results.json")
    d, tr, sel = r["dev"], r["train"], r["selection"]
    manifest=checked_manifest(r)
    pilot = read(RUNS/"P01p/u-0001/metrics.json")
    if not (HERE/"archive-manifest.json").exists():
        save(HERE/"archive-manifest.json",dict(root=str(HERE),updates=manifest))
    for name in ("hypothesis.md","protocol.md","review-response.md","results.json","result.md","archive-manifest.json"):
        shutil.copyfile(HERE/name,work/name)
    names = list(HERE.glob("*.py"))+[HERE/n for n in ("actor-lock.json","training-lock.json","source-revision.json","budget.json","selection.json","learning-curves.png","train-curve.csv")]
    names += list((HERE/"evaluation").glob("*.md"))
    for p in ("P00","P02s","P04a","P04b","P04c","P05"):
        names += [RUNS/p/s for s in ("manifest.json","summary.json","episodes.jsonl")]
    for p in ("P01p","P01s","P03"):
        names += [RUNS/p/s for s in ("summary.json","updates.jsonl")]
    names += [RUNS/"P00/initial.pt",RUNS/"P01p/u-0001/episodes.jsonl",RUNS/"P01p/u-0001/actor.pt",RUNS/"P01s/u-0008/actor.pt",HERE/sel["weights"]]
    with zipfile.ZipFile(work/"ppo-evidence.zip","w",zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for path in sorted(set(names)):
            z.write(path,path.relative_to(HERE))
    assert (work/"ppo-evidence.zip").stat().st_size<=2_000_000
    score = sel["score"]
    summary = (f"На фиксированном E18-dev G05 дал {d['P00']['success']}/100 и короткий PPO {d['P02s']['success']}/100. "
               f"Длинные снимки P04a/b/c дали {d['P04a']['success']}/{d['P04b']['success']}/{d['P04c']['success']}, "
               f"выбран {sel['phase']} с {score}/100. При возврате жёсткого допуска P05 дал {d['P05']['success']}/100. "
               f"Выполнено {tr['updates']} обновлений на {tr['unique']} геометриях T01. Все исходные команды и терминалы доступны по реестру с SHA-256.")
    hypothesis=dict(id="h-ppo-extended-native",kind="hypothesis",text="Длительное полносетевое PPO с мягким допуском физических ходов повысит число финишей относительно G05 и короткого PPO.",refs=[],
        files=["hypothesis.md","protocol.md","review-response.md"],details=dict(status="awaiting_verification",parents=[],assumptions=["E18-dev допускает парное сравнение с G05."],
        scope="Только T01 и закреплённый E18-dev, восемь физических команд.",
        predictions=["Исходные 100 трасс равны G05.","Выбранный из трёх длинных снимков ≥66/100 и ≥2 сверх короткого."],
        falsifiers=["Недобор любого порога физического успеха."],support=[],against=[],alternatives=["Случайное исследование сокращает зацикливание на train, а жадный dev повторяет короткие циклы."],
        verification=[],uncertainty="Одна сотня одновременно служит для выбора из трёх снимков и разработки.",
        change="Первоначальный прогноз до штатных заездов E-0039.",next=["Независимая сверка P06 из выбранных весов."]))
    experiment=dict(id="x-ppo-native-long",kind="experiment",text=summary,refs=[hypothesis["id"]],files=["result.md","results.json","archive-manifest.json","ppo-evidence.zip"],
        details=dict(state="executed",method="Полносетевой PPO после одинакового G05, полный терминальный возврат, GAE, привилегированный критик и точная проверка формирования награды. Три заранее определённых снимка и контроль жёсткого допуска.",
        reproduce="Из корня лаборатории запустить & C:/Users/David/University/Diplom/venv/Scripts/python.exe -B C:/Users/David/University/Diplom/results/E-0039/analyze.py для сверки всех первичных журналов. Регламент независимого P06 в evaluation/handoff.md.",
        weights_sha256=sel["sha256"],evidence_sha256=sha(work/"ppo-evidence.zip"),pilot_gpu_change=pilot["changed_prob"],root=str(HERE)))
    save(work/"submission.json",dict(summary=summary,records=[hypothesis,experiment],
         next=["Проверяющему сопоставить P06 со всеми сырыми трассами выбранного снимка и проверить заключение по заранее заданным порогам."]))


if __name__=="__main__":
    main()
