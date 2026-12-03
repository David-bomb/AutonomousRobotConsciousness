# Воспроизведение E87

Команды выполняются из C:/Users/David/pers_projects/Codex_research_lab. Фиксированный путь Python использует среду Diplom. Для независимой автономной оценки загрузить функцию load_policy из results/E-0087/policy_impl.py, передав веса из handoff.json. Инициализировать новый объект на каждую карту E18-dev со штатным Environment и BlindView.observe, выполнять команды до первого терминального исхода. Записать имя, семейство, терминал, шаги, полные цифры команд в порядке tuple(Move), заправки, ремонты и факт успеха. Хеш входного dev и точная лента зарегистрированы в handoff.json по окончании F87-E.

Авторские точки входа в исходном порядке:

```powershell
$py87='C:/Users/David/University/Diplom/venv/Scripts/python.exe'
$dir87='C:/Users/David/University/Diplom/results/E-0087'
& $py87 -B "$dir87/common87.py"
& $py87 -B "$dir87/math87.py"
& $py87 -B "$dir87/fit87.py" F87-P
& $py87 -B "$dir87/data87.py"
& $py87 -B "$dir87/fit87.py" F87-A
& $py87 -B "$dir87/fit87.py" F87-B
& $py87 -B "$dir87/held87.py"
& $py87 -B "$dir87/physical87.py" F87-RP
& $py87 -B "$dir87/physical87.py" F87-RT
& $py87 -B "$dir87/physical87.py" F87-E
```

Эти точки входа создают каталоги эксклюзивно и сохраняют исходную попытку. Для нового опыта заранее зарегистрировать отдельный идентификатор. Самостоятельному проверяющему достаточно замороженных весов, кода вывода и независимого драйвера E18-dev. Исходные адресные веса Y05 нужны и на повторе, их SHA проверяет функция ranker().
На E18-dev в исходном запуске установлен torch.set_num_threads(1). [Зафиксированные версии Python, PyTorch, NumPy, SciPy и SHA каждого импортируемого проектного модуля](runtime-manifest.json).
