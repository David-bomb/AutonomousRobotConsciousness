# Направление к ближайшей топливной станции

Исходная среда находится в `C:/Users/David/University/Diplom`. Запускать из корня лаборатории в PowerShell. Для Python используется `C:/Users/David/University/Diplom/venv/Scripts/python.exe`. `DIPLOM_ROOT` и `LAB_ROOT` позволяют задать другие каталоги. Компилируемый модуль работает в Windows x64. Исходные данные, готовый DLL, веса, все карты и полные действия входят в реестр `delivery.json`. Для первоначального источника из 12 000 карт зафиксирован SHA в `bank-audit.json`.

```powershell
$py = 'C:/Users/David/University/Diplom/venv/Scripts/python.exe'
$d = 'projects/diplom-rl90-directions/family-fuel'
& "$d/build.cmd"
& $py -B "$d/bank_audit.py"
& $py -B "$d/data.py" logged --count 12000 --cap 160
& $py -B "$d/data.py" walk --start 0 --count 5200 --cap 84
& $py -B "$d/data.py" walk --start 5200 --count 4800 --cap 84
& $py -B "$d/data.py" walk --start 10000 --count 800 --cap 84
& $py -B "$d/data.py" walk --start 10800 --count 1200 --cap 90
& $py -B "$d/data.py" pick --count 100 --cap 110
& $py -B "$d/prepare.py"
& $py -B "$d/training.py" --epochs 12 --batch 1024
& $py -B "$d/evaluate_predict.py"
& $py -B "$d/audit_native.py"
& $py -B "$d/variant_choice.py" register
& $py -B "$d/hard_fit.py"
& $py -B "$d/evaluate_predict.py" --hard
& $py -B "$d/variant_choice.py" choose
```

Первичные блоки содержат `x`, `meta`, `idx`, `fam`, `tier`, `valid`. В каждой строке `x` идут 651 байт пространственного входа, 36 общих геометрических признаков, 24 признака для каждого из восьми ходов, восемь истинных меток. Метки `0,1,2,3` означают уменьшение, равенство, увеличение расстояния и недопустимый ход. Действия записаны в системе координат канонизированного изображения. `encoder.inputs` возвращает перестановку из фактических направлений в эти индексы. `meta` сохраняет шаг, линейную позицию, топливо, исправность, F, R, предыдущие F и R, выбранный канонический ход, число доступных ходов, число посещений F и R, номер маршрута, признак последнего спасаемого состояния, источник маршрута и предыдущее фактическое действие. Действия в строках физических поездок имеют обычный порядок `Move` среды.

Исходный код `family.cpp` включает независимые функции формирования штатного входа и учебной физики. На запуске используется только `fuel_input`. Цель разметки определяется BFS по полной тренировочной карте. Для обычного ученика четыре обучающие группы задаёт k-means на открытой морфологии. Для специализированного используются четыре семейства генератора. Маршрутизатор обеих сетей получает текущий открытый снимок. Совпадают начальные тензоры, архитектура, размер сети, индексы и веса примеров, число обновлений, learning rate и веса составных функций потерь. Пространственная основа общая и заморожена. При подготовке пакетов её признаки записаны в float16. Обычный запуск считает их в float32. Оба режима одинаковы для двух участников.

```powershell
& $py -B "$d/measure.py" register
& $py -B "$d/critical_routes.py" --register
& $py -B "$d/source_starts.py" register
& $py -B "$d/paired_routes.py" pick
# Если development-choice.json выбрал hard, дополнительно выполнить paired_routes.py pick --variant hard.
& $py -B "$d/measure.py" freeze
& $py -B "$d/paired_routes.py" first
& $py -B "$d/measure.py" first
& $py -B "$d/paired_routes.py" second
& $py -B "$d/measure.py" second
& $py -B "$d/critical_routes.py"
& $py -B "$d/critical_summary.py"
& $py -B "$d/original_starts.py"
& $py -B "$d/gate_diagnosis.py"
& $py -B "$d/source_starts.py" run
& $py -B "$d/source_starts.py" sum
& $py -B "$d/verify_routes.py" pick
& $py -B "$d/verify_routes.py" first
& $py -B "$d/verify_routes.py" second
& $py -B "$d/smoke_fuel.py" first
& $py -B "$d/trace_abi.py"
& $py -B "$d/seal_fuel.py"
```

Для нового обучения и новой заморозки следует создать отдельную рабочую копию. Скрипт `measure.py freeze` проверяет отсутствие предыдущей заморозки. `paired_routes.py` выполняет обычную физику до `SUCCESS`, `EMPTY`, `BROKEN` или `LIMIT`, разделяя воспроизведение общего префикса до первого различного решения. Полная физическая последовательность сохранена для каждого участника. `verify_routes.py` заново проигрывает каждую последовательность из `pick-routes.jsonl`, `held-first.jsonl`, `held-second.jsonl` по исходным правилам среды. `critical-routes.jsonl` содержит исходные индексы и номер шага для восстановления начальной позиции по `logged-trips.jsonl`.

Стандартная штатная точка входа вызывается как `fuel_entry.load(selection_bytes).scores(observation)`. `selection.json` выбирает сеть с семейной разметкой, `ordinary-selection.json` выбирает сопоставимый контроль. Любой новый эпизод определяется штатным `last_move is None`. Между шагами сохраняется только предыдущее значение каждого из двух расстояний. Хеши исходников, моделей, DLL, общей основы и унаследованных компонентов wave9 перечислены в `seal.json` и `ordinary-seal.json`.

Дополнительный опыт с различением плато и роста F записан после анализа подбора. `rise_followup.py register`, `pick`, `lock`, `check`, `sum` последовательно фиксируют отдельные 200 учебных геометрий, проводят подбор, закрепляют его решение, выполняют полные поездки и сохраняют результаты. Здесь используются исходные замороженные веса. Эти геометрии отделены от 400 карт вторичной серии и от обеих новых сотен.
