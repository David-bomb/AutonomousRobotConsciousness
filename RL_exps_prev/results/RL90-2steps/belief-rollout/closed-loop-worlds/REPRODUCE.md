# Воспроизведение

Команды запускаются из корня Codex Research Lab в PowerShell. Численные расчёты используют Python из среды Diplom с NumPy и PyTorch. Для сборки DLL установлен MSVC 2019 x64. Папка `native` содержит снимок исходников общего генератора, эмпирический банк шаблонов пути, адаптер и собранную DLL. Точные SHA-256 источников находятся в `native/upstream.json`, зависимости W9 и исходники физики — в `runtime-provenance.json`.

```powershell
$belief = 'projects/diplom-rl90-belief-rollout/closed-loop-worlds'
$py = 'C:/Users/David/University/Diplom/venv/Scripts/python.exe'
python -B "$belief/vendor.py"
& "$belief/native/build.cmd"
& $py -B "$belief/prepare.py"
python -B "$belief/check_actual.py"
python -B "$belief/archive_real.py"
python -B "$belief/register.py"
& $py -B "$belief/measure.py" parity
& $py -B "$belief/measure.py" pilot
& $py -B "$belief/measure.py" scale
& $py -B "$belief/measure.py" full
& $py -B "$belief/continue_study.py"
```

Для точного повторения исходного сравнения на машине с иной производительностью используйте поставляемый `scale.json` и `terminal-scale.json`. В них сохранены количество карт и списки вмешательств, выбранные по измеренной тогда стоимости. Сценарии пропускают уже готовые отдельные результаты. Чистый повтор выполняют в отдельной рабочей копии.

`prepare.py` извлекает штатные снимки из фактического префикса до вмешательства. В `public.json` поля `index,geometry,step` служат ключами для разбивки и сверки. В расчёт оценки функция `core.rollout(v,pair,own,alt,maximum)` принимает только объект наблюдения, предыдущие показания и рассматриваемые действия. Истинные исходы записаны в отдельных `actual-train.json` и `actual-held.json`. Сжатая копия оригинальных стартов и полных журналов — `actual-traces.zip`.

Следующие команды запускают проверку на новых наборах при выполнении порога причинного сравнения.

```powershell
& $py -B "$belief/cold.py" freeze
foreach ($group in 'pick','first','second') {
    & $py -B "$belief/cold.py" run $group
    & $py -B "$belief/cold.py" summarize $group
}
```

Все этапы сохраняют полные парные записи, включая ухудшения и равные исходы. Поставляемые `predictions/` содержат карты в виде построчного ASCII и последовательности команд в шестнадцатеричной записи. Типы ходов соответствуют порядку `N,E,S,W,NE,SE,SW,NW`. `terminal-full/` хранит SHA-256 тех же геометрий и полные терминальные трассы. Для доказанного цикла `cycle_start` указывает позицию начала повторяемого суффикса среди уже выполненных команд.

Проверки непосредственного гипотетического финиша, повторного выбора и стоимости выполняются отдельными командами.

```powershell
& $py -B "$belief/check_terminal.py"
& $py -B "$belief/check_terminal.py" --pilot-cycles
& $py -B "$belief/runtime_smoke.py" build
python -B "$belief/seal.py"
python -B "$belief/publish_runtime.py"
& $py -B "$belief/post_checks.py"
```

Для вложенного сравнения числа миров выполните `world_count.py run`, `world_count.py report` и `check_hyp.py world-count`. Файлы `world-count-plan.json` и `world-count-assessment.json` описывают выборку и устойчивость пороговых решений. Если терминальное правило достигает собственного порога перспективной проверки, его отдельную конфигурацию и результаты создают `terminal_cold.py freeze`, затем `terminal_cold.py run <bank>` и `terminal_cold.py report <bank>`.
