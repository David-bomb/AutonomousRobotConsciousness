# Воспроизведение

Исходный каталог лаборатории служит рабочим каталогом для всех команд. Данные 1600 тренировочных карт, выбранные 153 исходные ленты W9, записи наблюдений, исходный код, DLL, фиксированные режимы и квитанции SHA-256 приложены к пакету. Журнал `natural/<index>.json` содержит полную реальную ленту W9 в шестнадцатеричных байтах в порядке `maze.interface.Move`. Целочисленные u и v кодируются как x + width·y при нулевом начале.

```powershell
$wfPath = 'projects/diplom-rl90-witness-exit/last-frontier'
$wfPy = 'C:/Users/David/University/Diplom/venv/Scripts/python.exe'
& "$wfPath/build.cmd"
& $wfPy -B "$wfPath/proof.py"
& $wfPy -B "$wfPath/measure.py" witness
& $wfPy -B "$wfPath/measure.py" natural
& $wfPy -B "$wfPath/canonical_proof.py"
& $wfPy -B "$wfPath/independent.py"
& $wfPy -B "$wfPath/summarize.py"
& $wfPy -B "$wfPath/directions.py"
& $wfPy -B "$wfPath/check_entry.py"
& $wfPy -B "$wfPath/report.py"
```

`proof.py` и `measure.py` возобновляют работу по готовым картам. Для пересчёта с нуля скопируйте исходники, `frontier.dll` и конфигурации в новый каталог исследования без `witnesses`, `witness-checks` и `natural`. Сырой первичный материал находится в Diplom `results/E-0016/sequence/spatial/large.jsonl`, а сохранённые команды W9 и начальные индексы — в разрешённых источниках Lab `projects/diplom-rl90/survey/router-trips` и `late-reflection-sample.json`. Имеющийся пакет позволяет повторить итоговый анализ и полные физические свидетели непосредственно из поставляемых записей. Компилятор для сборки DLL — Visual Studio 2019 Build Tools x64. Для измерений использованы Python 3.13 и штатная среда проекта.

Независимая проверка `independent.py` обходит расширенное пространство состояний. До проверяемого ребра разрешены возвращения в K, после него перемещения возможны только по вершинам вне K. Алгоритм сверяет все возможные j на выбранных широких снимках и во всех затронутых поездках. `canonical_proof.py` проигрывает исходные гарантийные ленты в штатном `maze.environment.Environment` и сверяет каждый кадр со второй реализацией.

Обычный вход `entry.py::load(config_bytes).scores(view)` принимает конфигурацию `selection.json` для экспериментального режима с длиной, `topology.json` для абляции и `wave9.json` для W9. У каждой карты новый экземпляр с очищенной парой F/R. Подробности выпуска и использования внешних зависимостей приведены в `seal.json`. Физические последствия применения диагностического направления на новых стартах бывают предметом отдельного этапа с заранее зарегистрированным допуском.
