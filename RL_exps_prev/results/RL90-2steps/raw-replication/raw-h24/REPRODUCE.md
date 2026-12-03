# Воспроизведение raw-H24

Запускайте команды из корня Codex Research Lab. Использованные версии Python, NumPy и PyTorch входят в окружение Diplom. Все исполняемые зависимости и веса перечислены с SHA-256 в `seal.json`. Самостоятельный вход загружается функцией `entry.load((path / "selection.json").read_bytes())`. Каждая карта получает новый экземпляр. Выбранный ход — индекс максимальной из восьми оценок `scores(view)`.

```powershell
$repPath = 'projects/diplom-rl90-raw-replication/raw-h24'
$repPy = 'C:/Users/David/University/Diplom/venv/Scripts/python.exe'
& $repPy -B "$repPath/register.py" freeze
& $repPy -B "$repPath/register.py" banks
& $repPy -B "$repPath/rides.py" parity
& $repPy -B "$repPath/rides.py" parity-gate
& $repPy -B "$repPath/geometry_check.py" (Get-ChildItem -LiteralPath 'projects/diplom-rl90-mandatory-descent/critical-fuel' -Filter 'bank-*.jsonl').FullName 'projects/diplom-rl90-mandatory-descent/critical-fuel/geometry.txt'
& $repPy -B "$repPath/rides.py" run 893355101
& $repPy -B "$repPath/rides.py" run 893355102
& $repPy -B "$repPath/compare.py" primary
```

`coordinate.py` соблюдает развилку протокола и запускает условные 893355111–114 и общий dev только при прохождении первичного порога. Для полностью нового прогона скопируйте исходники, зарегистрированные банки и замороженные JSON в отдельный лабораторный каталог без `physical-*`, `single-*` и `parity`. Запустите `rides.py parity` перед `coordinate.py`. На месте программы проверки пропускают уже законченные карты. Параметры `--offset 0 --stride 2` и `--offset 1 --stride 2` делят вычисление на две независимые части.

```powershell
& $repPy -B "$repPath/rides.py" one 893355101
& $repPy -B "$repPath/rides.py" one 893355102
& $repPy -B "$repPath/compare.py" single
& $repPy -B "$repPath/audit.py"
& $repPy -B "$repPath/report.py"
```

Полные командные пути записаны в `physical-<seed>/<index>.json` и в `single-<seed>/<index>.json` шестнадцатеричными байтами из `maze.interface.Move`. `parity` содержит по карте SHA команд исходного запуска и нового контроллера. Файл `protocol.json` содержит первичное предсказание и критерии. `banks.json` вместе с `concurrent-check.json` позволяют повторить сверку идентичности геометрий. После публикации команда `smoke.py` проигрывает выбранные полные эпизоды через физически загруженный экземпляр из папки Diplom.
