from pathlib import Path
import shutil
import zipfile
from experiment import HERE,RUNS,load,save,sha


def main():
    work=Path.cwd()/"projects/blind-navigation-beliefs/work/footprints/attempt-1"
    r=load(HERE/"results.json")
    audit=r["audit"]
    score={k:v["success"] for k,v in r["dev"].items()}
    for name in ("hypothesis.md","protocol.md","proof.md","review-response.md","results.json","result.md","freeze.json"):
        shutil.copyfile(HERE/name,work/name)
    with zipfile.ZipFile(work/"footprints-evidence.zip","w",zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        paths=list(HERE.glob("*.py"))+list((HERE/"evaluation").glob("*.md"))+[HERE/"increment-protocol.md"]
        for root in RUNS.iterdir():
            if root.name=="FL05":
                continue
            paths.extend(p for p in root.iterdir() if p.is_file())
        for p in paths:
            z.write(p,p.relative_to(HERE))
    assert (work/"footprints-evidence.zip").stat().st_size<=2_000_000
    summary=(f"На 240 T01 граф дал дополнительный положительный сертификат на {audit['extra_maps']} картах, "
             f"изменил физический ход на {audit['changed_maps']}. Ложных сертификатов обоих знаков 0. "
             f"На dev G05 {score['G05']}/100, исходные локальная и графовая политики {score['FL02L']}/{score['FL02G']}, "
             f"после 256 штатных T01-эпизодов на одних весах {score['FL04L']}/{score['FL04G']}.")
    inc=load(RUNS/"FL06G/summary.json")
    summary+=f" При сохранении всех исходных эвристик G05 добавление только положительного сертификата дало {inc['success']}/100. "
    h=dict(id="h-footprints-observation-coverage",kind="hypothesis",text="Связность центров после удаления станций усилит достоверное покрытие и улучшит физические финиши.",
        refs=[],files=["hypothesis.md","protocol.md","proof.md","review-response.md"],details=dict(status="awaiting_verification",
        parents=[],assumptions=["Раскрываются только реальные окна, а предразмечаются только станции."],
        scope="Текущий BlindView, история посещения видов F и R. Истина FL01 из T01.",
        predictions=["0 ложных свидетельств обоих знаков.","Дополнительное покрытие на ≥12/240 карт.","После RL граф ≥2 сверх локального и ≥1 сверх собственной исходной политики."],
        falsifiers=["Ложный сертификат на настоящем снимке.","Недобор отдельного количественного порога."],support=[],against=[],
        alternatives=["Ресурс был восстановлен слишком давно, чтобы свидетельство посещения делало прямой путь к B безопасным."],
        verification=[],uncertainty="Ограниченный объём новых эпизодов и фиксированная dev-сотня.",
        change="Первоначальный прогноз до измерений.",next=["Проверить повтор FL05 и сырые T01-свидетельства."]))
    exp=dict(id="x-footprints-native-actions",kind="experiment",text=summary,refs=[h["id"]],
        files=["result.md","results.json","freeze.json","footprints-evidence.zip"],details=dict(state="executed",
        method="Контроль локального покрытия, физические поездки G05 с теневым аудитом, CUDA REINFORCE 16 обновлений по 16 полных эпизодов, парные политики на dev.",
        reproduce="Из лаборатории & C:/Users/David/University/Diplom/venv/Scripts/python.exe -B C:/Users/David/University/Diplom/results/E-0048/analyze.py. Независимый FL05 описан в evaluation/handoff.md.",
        primary=str(HERE),evidence_sha256=sha(work/"footprints-evidence.zip")))
    save(work/"submission.json",dict(summary=summary,records=[h,exp],next=["Сопоставить независимый FL05 с эталонными трассами FL04G."]))


if __name__=="__main__":
    main()
