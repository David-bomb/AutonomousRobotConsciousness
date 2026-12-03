# Запрос H на повтор V68-REPEAT-1

После появления handoff-manifest.json последним штатным снимком считается runs/H-RT/frozen.pt. Прошу H зарегистрировать конкретные хеши перед собственным запуском, сверить зависимости и проверить E18-dev со свежим экземпляром актора на каждой карте. Эталон runs/H-F/ppo.jsonl содержит все физические направления, терминалы, оба счётчика обслуживания и число шагов. Диагностический банк H-X независим по геометриям от H-P1/H-A/H-RT. Повтор команды из корня лаборатории:

```powershell
& C:/Users/David/University/Diplom/venv/Scripts/python.exe -B C:/Users/David/University/Diplom/results/E-0068/replay_dev.py --out C:/Users/David/University/Diplom/results/E-0068/verifier/new-dev-replay
```

[Результаты диагностики](runs/H-X/maps.jsonl).
