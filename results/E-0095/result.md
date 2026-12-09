# E-0095 · Поэтапное обучение на CUDA

Лучший результат на фиксированной E-0020 — **1/100**, конфигурация C95-070. Полностью проверен зарегистрированный конечный перебор; порог 50/100 не достигнут.

Завершено 80 конфигураций, замороженных политик на зачётной сотне — 5. Для каждого кандидата учтены все 100 карт, одна поездка на карту. [Лучшие веса](runs/C95-070/s0-n900/weights.pt) · [Регистрация кандидата](official/ce2d8ffc06a586c67107c4fec200492a29cb67caebba6e9ef7f1d7c6ff65a4ff/nomination.json) · [100 исходов](official/ce2d8ffc06a586c67107c4fec200492a29cb67caebba6e9ef7f1d7c6ff65a4ff/rides.jsonl)

| Блок отбора | Снимок | Финиши на E-0020 |
|---|---|---:|
| dqn | [C95-046](official/74a78d802896bca27b8ec0967808849faea34e527f1dea10b7dffde641d6d156/result.json) | 0/100 |
| q | [C95-068](official/b6c7f2f5c4f9d269ae97ba91f2074eebd1d853a2c69b95f9fe4d9d56b42ca9f4/result.json) | 0/100 |
| sarsa | [C95-070](official/ce2d8ffc06a586c67107c4fec200492a29cb67caebba6e9ef7f1d7c6ff65a4ff/result.json) | 1/100 |
| ppo | [C95-074](official/844c4010f7411b6604dcf8487f9244943642e310cbc345cda48c18567a36b3fd/result.json) | 0/100 |
| reinforce | [C95-078](official/8f2a138e2d38ebea5d1c2576d775203b9d6189467a409178b33f977d3ebfd56c/result.json) | 0/100 |

| Конфигурация | Алгоритм и порядок | Команды | Учебные карты | Dev из 100 | Остановка на этапе |
|---|---|---:|---:|---:|---:|
| [C95-001](runs/C95-001/result.json) | dqn / adaptive | 200911 | 80 | — | 1 |
| [C95-002](runs/C95-002/result.json) | dqn / mixed | 267745 | 900 | 0 | — |
| [C95-003](runs/C95-003/result.json) | dqn / adaptive | 200857 | 80 | — | 1 |
| [C95-004](runs/C95-004/result.json) | dqn / mixed | 269204 | 900 | 0 | — |
| [C95-005](runs/C95-005/result.json) | dqn / adaptive | 201709 | 80 | — | 1 |
| [C95-006](runs/C95-006/result.json) | dqn / mixed | 268523 | 900 | 0 | — |
| [C95-007](runs/C95-007/result.json) | dqn / adaptive | 200672 | 80 | — | 1 |
| [C95-008](runs/C95-008/result.json) | dqn / mixed | 268815 | 900 | 0 | — |
| [C95-009](runs/C95-009/result.json) | dqn / adaptive | 199172 | 80 | — | 1 |
| [C95-010](runs/C95-010/result.json) | dqn / mixed | 265961 | 900 | 0 | — |
| [C95-011](runs/C95-011/result.json) | dqn / adaptive | 199790 | 80 | — | 1 |
| [C95-012](runs/C95-012/result.json) | dqn / mixed | 267503 | 900 | 0 | — |
| [C95-013](runs/C95-013/result.json) | dqn / adaptive | 200189 | 80 | — | 1 |
| [C95-014](runs/C95-014/result.json) | dqn / mixed | 266604 | 900 | 0 | — |
| [C95-015](runs/C95-015/result.json) | dqn / adaptive | 198275 | 80 | — | 1 |
| [C95-016](runs/C95-016/result.json) | dqn / mixed | 268251 | 900 | 0 | — |
| [C95-017](runs/C95-017/result.json) | dqn / adaptive | 199662 | 80 | — | 1 |
| [C95-018](runs/C95-018/result.json) | dqn / mixed | 267021 | 900 | 0 | — |
| [C95-019](runs/C95-019/result.json) | dqn / adaptive | 203189 | 80 | — | 1 |
| [C95-020](runs/C95-020/result.json) | dqn / mixed | 269941 | 900 | 0 | — |
| [C95-021](runs/C95-021/result.json) | dqn / adaptive | 201497 | 80 | — | 1 |
| [C95-022](runs/C95-022/result.json) | dqn / mixed | 268697 | 900 | 0 | — |
| [C95-023](runs/C95-023/result.json) | dqn / adaptive | 200085 | 80 | — | 1 |
| [C95-024](runs/C95-024/result.json) | dqn / mixed | 269294 | 900 | 0 | — |
| [C95-025](runs/C95-025/result.json) | dqn / adaptive | 199895 | 80 | — | 1 |
| [C95-026](runs/C95-026/result.json) | dqn / mixed | 268983 | 900 | 0 | — |
| [C95-027](runs/C95-027/result.json) | dqn / adaptive | 202355 | 80 | — | 1 |
| [C95-028](runs/C95-028/result.json) | dqn / mixed | 265636 | 900 | 0 | — |
| [C95-029](runs/C95-029/result.json) | dqn / adaptive | 200060 | 80 | — | 1 |
| [C95-030](runs/C95-030/result.json) | dqn / mixed | 268851 | 900 | 0 | — |
| [C95-031](runs/C95-031/result.json) | dqn / adaptive | 200998 | 80 | — | 1 |
| [C95-032](runs/C95-032/result.json) | dqn / mixed | 265763 | 900 | 0 | — |
| [C95-033](runs/C95-033/result.json) | dqn / adaptive | 200408 | 80 | — | 1 |
| [C95-034](runs/C95-034/result.json) | dqn / mixed | 269690 | 900 | 0 | — |
| [C95-035](runs/C95-035/result.json) | dqn / adaptive | 203128 | 80 | — | 1 |
| [C95-036](runs/C95-036/result.json) | dqn / mixed | 266885 | 900 | 0 | — |
| [C95-037](runs/C95-037/result.json) | dqn / adaptive | 201257 | 80 | — | 1 |
| [C95-038](runs/C95-038/result.json) | dqn / mixed | 269270 | 900 | 0 | — |
| [C95-039](runs/C95-039/result.json) | dqn / adaptive | 201072 | 80 | — | 1 |
| [C95-040](runs/C95-040/result.json) | dqn / mixed | 269247 | 900 | 0 | — |
| [C95-041](runs/C95-041/result.json) | dqn / adaptive | 200963 | 80 | — | 1 |
| [C95-042](runs/C95-042/result.json) | dqn / mixed | 266815 | 900 | 0 | — |
| [C95-043](runs/C95-043/result.json) | dqn / adaptive | 201822 | 80 | — | 1 |
| [C95-044](runs/C95-044/result.json) | dqn / mixed | 267471 | 900 | 0 | — |
| [C95-045](runs/C95-045/result.json) | dqn / adaptive | 199552 | 80 | — | 1 |
| [C95-046](runs/C95-046/result.json) | dqn / mixed | 270175 | 900 | 0 | — |
| [C95-047](runs/C95-047/result.json) | dqn / adaptive | 202360 | 80 | — | 1 |
| [C95-048](runs/C95-048/result.json) | dqn / mixed | 268932 | 900 | 0 | — |
| [C95-049](runs/C95-049/result.json) | dqn / adaptive | 200528 | 80 | — | 1 |
| [C95-050](runs/C95-050/result.json) | dqn / mixed | 264694 | 900 | 0 | — |
| [C95-051](runs/C95-051/result.json) | dqn / adaptive | 200821 | 80 | — | 1 |
| [C95-052](runs/C95-052/result.json) | dqn / mixed | 271128 | 900 | 0 | — |
| [C95-053](runs/C95-053/result.json) | dqn / adaptive | 197783 | 80 | — | 1 |
| [C95-054](runs/C95-054/result.json) | dqn / mixed | 272053 | 900 | 0 | — |
| [C95-055](runs/C95-055/result.json) | dqn / adaptive | 201096 | 80 | — | 1 |
| [C95-056](runs/C95-056/result.json) | dqn / mixed | 268737 | 900 | 0 | — |
| [C95-057](runs/C95-057/result.json) | dqn / adaptive | 199840 | 80 | — | 1 |
| [C95-058](runs/C95-058/result.json) | dqn / mixed | 268871 | 900 | 0 | — |
| [C95-059](runs/C95-059/result.json) | dqn / adaptive | 201651 | 80 | — | 1 |
| [C95-060](runs/C95-060/result.json) | dqn / mixed | 267882 | 900 | 0 | — |
| [C95-061](runs/C95-061/result.json) | dqn / adaptive | 198348 | 80 | — | 1 |
| [C95-062](runs/C95-062/result.json) | dqn / mixed | 271560 | 900 | 0 | — |
| [C95-063](runs/C95-063/result.json) | dqn / adaptive | 199354 | 80 | — | 1 |
| [C95-064](runs/C95-064/result.json) | dqn / mixed | 265833 | 900 | 0 | — |
| [C95-065](runs/C95-065/result.json) | q / adaptive | 200676 | 80 | — | 1 |
| [C95-066](runs/C95-066/result.json) | q / mixed | 267279 | 900 | 0 | — |
| [C95-067](runs/C95-067/result.json) | q / adaptive | 202082 | 80 | — | 1 |
| [C95-068](runs/C95-068/result.json) | q / mixed | 268195 | 900 | 0 | — |
| [C95-069](runs/C95-069/result.json) | sarsa / adaptive | 202160 | 80 | — | 1 |
| [C95-070](runs/C95-070/result.json) | sarsa / mixed | 269554 | 900 | 0 | — |
| [C95-071](runs/C95-071/result.json) | sarsa / adaptive | 201530 | 80 | — | 1 |
| [C95-072](runs/C95-072/result.json) | sarsa / mixed | 267257 | 900 | 0 | — |
| [C95-073](runs/C95-073/result.json) | ppo / adaptive | 199269 | 80 | — | 1 |
| [C95-074](runs/C95-074/result.json) | ppo / mixed | 267063 | 900 | 0 | — |
| [C95-075](runs/C95-075/result.json) | ppo / adaptive | 202335 | 80 | — | 1 |
| [C95-076](runs/C95-076/result.json) | ppo / mixed | 267741 | 900 | 0 | — |
| [C95-077](runs/C95-077/result.json) | reinforce / adaptive | 201170 | 80 | — | 1 |
| [C95-078](runs/C95-078/result.json) | reinforce / mixed | 266982 | 900 | 0 | — |
| [C95-079](runs/C95-079/result.json) | reinforce / adaptive | 201258 | 80 | — | 1 |
| [C95-080](runs/C95-080/result.json) | reinforce / mixed | 270637 | 900 | 0 | — |

Счёт относится к сохранённой валидационной сотне и данной сетке параметров. Поэпизодные данные и распределения награды доступны для каждого размера выборки. [Сверка охвата и награды](coverage-audit.json) · [Манифест](matrix.json) · [Журнал RL](../../docs/experiments/journal.md#поэтапное-обучение-rl)

На 16 общих учебных стартах после достижения максимума первого этапа максимальная оценка Q превысила верхнюю границу возврата 1 на 16, 16 и 11 картах соответственно для C95-001, C95-003 и C95-005. Это измерение относится к указанным снимкам. [Значения по картам](q-range.json)
