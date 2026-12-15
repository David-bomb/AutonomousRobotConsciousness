# Воспроизведение E-0029

Сохранённые покартные сравнения проверяются из корня лаборатории без симуляции.

```powershell
$exp = 'C:/Users/David/University/Diplom/results/E-0029'
python -B "$exp/summarize.py"
python -B "$exp/summarize_outcome.py"
python -B "$exp/summarize_start.py"
```

Каждая команда сверяет собственные первичные журналы с замороженными весами и формирует сводный JSON в runs. Для выбранных снимков O02, O06 и O10 предусмотрены манифесты с абсолютными путями, SHA-256, эталонной последовательностью команд и правилами импорта. Запускать опубликованный модуль соответствующего снимка в отдельном процессе. В начале каждого dev-эпизода создать штатную Environment с исходными параметрами строки dev-банка и новый актор через load_policy(weights_path). Каждый шаг получает BlindView.observe(env.view) и возвращает один Move. Параметры вывода — CPU float32 и один поток. [O02](runs/O02-handoff.json) · [O06](runs/O06-handoff.json) · [O10](runs/O10-handoff.json)

Исторический порядок запуска в штатном Diplom/venv с Python 3.13.2 и PyTorch 2.8.0+cu129 приведён ниже. Исполненные ID защищены от перезаписи.

| Драйвер | Последовательность ID |
|---|---|
| run.py | O00, O01d, O01s, O02, затем O03t и O03p |
| run_outcome.py | O04b и O04d, затем O05s, O06 и O07p |
| run_start.py с аргументом --review start-review.md | O08b и O08d, затем O09s, O10 и O11p |
| start_update.py | O10m после O10 |

O10m проверяет детерминированный первый ход на стартовых наблюдениях T00 без выполнения физической команды. Источники и параметры трёх серий заданы в протоколах. [O-v1](protocol.md) · [O-v2](protocol-counterfactual.md) · [O-v3](protocol-start.md)
