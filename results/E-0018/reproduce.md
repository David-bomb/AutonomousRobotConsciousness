# Воспроизведение E-0018

Запуск в PowerShell из корня Diplom, в Python 3.13 с пакетами из [requirements.txt](requirements.txt). В исходном запуске использованы NumPy 2.2.6, SciPy 1.17.1 и PyTorch 2.8.0+cu129; обе политики работают на CPU. В Git база Diplom имела HEAD `08e18605c7f94ad897c609f5235125bdd292503a` с локальными изменениями пользователя. Хеши реально использованных исходников среды находятся в [аудите корпуса](data/audit.json).

```powershell
$dip = (Get-Location).Path
$expDir = Join-Path $dip 'results/E-0018'
$pythonExe = Join-Path $dip 'venv/Scripts/python.exe'
$env:PYTHONPATH = "$dip;$expDir"
$env:PYTHONDONTWRITEBYTECODE = '1'
$repeatDir = Join-Path $dip 'tmp/E-0018-repeat'
```

Команды ниже воспроизводят корпус E-0018 с исходным seed в отдельном каталоге. Для выпуска дополнительных геометрий порядок выбора seed и сверки с прежними партиями описан в [справочнике учебных карт](training-maps.md).

```powershell
& $pythonExe -B "$expDir/data/generate.py" "$repeatDir/data" --diplom $dip --seed 180012
& $pythonExe -B "$expDir/audit/audit_splits.py" --train "$repeatDir/data/train.jsonl" --dev "$repeatDir/data/dev.jsonl" --diplom $dip --out "$repeatDir/splits.json"
& $pythonExe -B "$expDir/test_policy.py"
& $pythonExe -B "$expDir/run.py" --workers 6 fit --data "$repeatDir/data" --output "$repeatDir/linear"
& $pythonExe -B "$expDir/check_fit.py" --data "$repeatDir/data" --fit "$repeatDir/linear" --out "$repeatDir/check-linear.json"
& $pythonExe -B "$expDir/actor/train.py" --data "$repeatDir/data" --output "$repeatDir/neural"
```

Сохранённое решение выбиралось по [правилу отбора](selection.md). Вызов ниже повторяет только итоговую оценку, проверяет целостность выбранного комплекта и независимо проигрывает все выданные команды в штатной среде. Политика в каждой поездке получает новый экземпляр памяти.

```powershell
New-Item -ItemType Directory -Force -Path $repeatDir | Out-Null
& $pythonExe -B "$expDir/release.py" final --manifest "$expDir/sealed.json" --bank "$dip/maze/datasets/diverse-100.jsonl" --out "$repeatDir/final.json"
& $pythonExe -B "$expDir/replay.py" --result "$repeatDir/final.json" --diplom $dip --out "$repeatDir/replay.json"
```
