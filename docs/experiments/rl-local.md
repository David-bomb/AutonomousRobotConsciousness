# Локальные материалы экспериментов RL

[Сводка T-0004](README.md#обучение-с-нуля-по-t-0004) · [Текущий статус](../status.md) · [Архивная точка E-0119](E-0119-spatial.md#как-продолжить)

Этот указатель связывает карточки и журнал с материалами, которые хранятся отдельно от Git. Сначала выберите серию, затем добавьте указанный в таблице путь к каталогу серии. Символ `#` отделяет заголовок внутри документа. Путь описывает место хранения. Доступ к закрытым наборам и их архивам требует отдельного разрешения.

[E-0102](#e-0102) · [E-0112](#e-0112) · [E-0113](#e-0113) · [E-0114](#e-0114) · [E-0115](#e-0115) · [E-0116](#e-0116) · [E-0117](#e-0117) · [E-0118](#e-0118) · [E-0119](#e-0119)

В исторических записях E-0103–E-0112 сохранились прямые ссылки на локальные отчёты и ленты. Отдельные журналы reviewer также ссылаются на рабочие файлы, например на каталог `exec/` в E-0116. Для таких переходов нужен полный рабочий каталог Diplom. В этом указателе собраны пути из обновлённых карточек и журнала RL.

## Контрольные суммы журналов reviewer

Для каждого опыта приведён SHA-256 файла `results/<серия>/control/REVIEW.md` на момент сверки 23 декабря 2026 года. Для E-0119 последняя запись — V6.14.

| Серия | Версия журнала | SHA-256 |
|---|---|---|
| E-0114 | Локально | `a5a66ce1d3f18ad01ca480a6088c9e29eec48a22250a3da700e5ac63a84c0f7e` |
| E-0115 | Локально | `c2ae48708f62332606d44573235272e93656308a78d916a37f6ee88d3d662619` |
| E-0116 | [В Git](../../results/E-0116/control/REVIEW.md) | `ba081564e842e0b1277cbfe51af93f1ef9556e926c51391e65a9a749c116dbda` |
| E-0117 | Локально | `f6ef78ca190492bf2df8364355eda93dfa65768401a2e7e23b9226a35a86db42` |
| E-0118 | [В Git](../../results/E-0118/control/REVIEW.md) | `24caa6fd3b8c939eb9a14735d6173c8adafc6ff844add3badcf501ac5cef5c35` |
| E-0119 | Локально | `83c58f7a9e12cef8324b9715f8a55e0dbdace241d5e0ab080d015d642decbaf7` |

## E-0102

Путь указан от корня Diplom.

| Ссылка в документации | Локальный путь |
|---|---|
| <a id="e-0102-58ff703630"></a>Результаты по каждой карте | `docs/experiments/E-0102-service-on-validation.md` |

## E-0112

Пути от `results/E-0112/`.

| Ссылка в документации | Локальный путь |
|---|---|
| <a id="e-0112-39041ced13"></a>Сверка исходников | `checks/code-after-m1/ecc08a592e/roots.json` |
| <a id="e-0112-70dd60dd41"></a>Состояния и бюджеты | `checks/cut-assessment/4aee1e80bb/registration.json` |
| <a id="e-0112-9121678667"></a>Проверка Adam | `checks/early-clocks/397d11a135/roots.json` |
| <a id="e-0112-9b784cbf99"></a>инициализации | `checks/initial-weights/9297c2841a/verified.json` |
| <a id="e-0112-b0bf6636fc"></a>Обе рабочие линии | `checks/m71-v1/attempts/0001/completed.json` |
| <a id="e-0112-e48c8a4caa"></a>Архив | `checks/m71-v1/inputs/seal.json` |
| <a id="e-0112-2ca0b892f0"></a>Полные настройки и привязки | `checks/m71-v1/registered.json` |
| <a id="e-0112-1d54a666c3"></a>Регистрация | `checks/m71-v1/tests/c9b3544707c449/registration.json` |
| <a id="e-0112-e5b080eae0"></a>Область и веса | `checks/resumed-assessments/bbc790111d/declaration.json` |
| <a id="e-0112-2bad7dbcaf"></a>регистрация | `checks/resumed-assessments/bbc790111d/registered.json` |
| <a id="e-0112-29c1c9020d"></a>26 новых состояний | `checks/seed-boundaries/d33b83d203/frozen.json` |
| <a id="e-0112-7af02a337f"></a>первичной регистрации | `checks/seed-boundaries/d33b83d203/registration.json` |

## E-0113

Пути от `results/E-0113/`.

[Отчёт о переносе](../../results/E-0113/reports/series-j.json) и [границы воспроизводимости](E-0113-recovery.md#границы-воспроизводимости) доступны в Git. Для выполнения J-01 и J-02 необходим полный локальный комплект.

| Ссылка в документации | Локальный путь |
|---|---|
| <a id="e-0113-d57f890634"></a>зафиксированных родителей | `archives/J-before-01/manifest.json` |
| <a id="e-0113-d7e7add406"></a>печати | `archives/J-before-01/seal.json` |
| <a id="e-0113-daec81544b"></a>подтверждение | `assignments/j-final-01/sealed.json` |
| <a id="e-0113-be62420826"></a>Назначение обеих линий | `assignments/j-final-01/slate.json` |
| <a id="e-0113-abaa0c28ec"></a>Проект варианта B | `bounded113.py` |
| <a id="e-0113-f794c98be5"></a>Синтетический контроль | `ccheck113.py` |
| <a id="e-0113-d54025a291"></a>Проверка на CUDA | `checks/4e92a99813fd6a/verified.json` |
| <a id="e-0113-001cb26baa"></a>Подтверждение | `checks/bounded-8b23dbfbf33f16/verified.json` |
| <a id="e-0113-0a450a6570"></a>Свидетельство | `checks/g-7a218749cf3b44/verified.json` |
| <a id="e-0113-b29e8e2b04"></a>Проверка коротких обучений | `checks/h-13f01bd0d68e06/pilot.json` |
| <a id="e-0113-5e34ccec48"></a>Подтверждение | `checks/h-13f01bd0d68e06/verified.json` |
| <a id="e-0113-2b75996d27"></a>Техническая проверка J | `checks/j-first-01/passed.json` |
| <a id="e-0113-304e59c481"></a>Контроль | `checks/mixed-fafa8d55d3295a/verified.json` |
| <a id="e-0113-17ef740cfb"></a>регистрация | `checks/practice-007d2d596f2541/registration.json` |
| <a id="e-0113-15ce61a78f"></a>Подтверждение | `checks/practice-534416db6c15d8/verified.json` |
| <a id="e-0113-d85bd83d03"></a>Подтверждение | `checks/preference-3e64d6cc2ec6c0/verified.json` |
| <a id="e-0113-4d36e82c23"></a>Синтетическая проверка | `checks/relabel-d895b9f3f292d0/verified.json` |
| <a id="e-0113-b16ec50bd3"></a>Синтетическая проверка | `checks/score-15ace9355935d8/verified.json` |
| <a id="e-0113-6220efcf87"></a>Подтверждение | `checks/spatial-bda015cfc05413/verified.json` |
| <a id="e-0113-15e9017e76"></a>Сравнение | `compare113.py` |
| <a id="e-0113-fceccf0ee3"></a>Сравнение двух линий | `confirm/cap-probe-a--cap-probe-b.json` |
| <a id="e-0113-44f1ca5c13"></a>полном повторе продолжения | `confirm/j-transfer--check-j-transfer.json` |
| <a id="e-0113-38250e1bba"></a>Полная сверка | `confirm/probe-a--probe-b.json` |
| <a id="e-0113-e4b255a5cf"></a>Проверка двух коротких линий | `confirm/probe-j-one--probe-j-two.json` |
| <a id="e-0113-22b4b322b6"></a>допуска к dev | `cscore113.py` |
| <a id="e-0113-dae8edf11e"></a>линии | `ctrain113.py` |
| <a id="e-0113-9f59fb3105"></a>пример загрузки | `delivery-j-01/README.md` |
| <a id="e-0113-8c00cb7bb1"></a>Загрузка в отдельном процессе | `delivery-j-01/README.md#загрузка-в-отдельном-процессе` |
| <a id="e-0113-fcc0867bdf"></a>Проверка без карт | `delivery-j-01/README.md#проверка-без-карт` |
| <a id="e-0113-8fb3156dcd"></a>контрольных сумм | `delivery-j-01/SHA256SUMS` |
| <a id="e-0113-7b6bdec0f2"></a>Автономный аудит J | `delivery-j-02/README.md` |
| <a id="e-0113-6d060e2ef5"></a>отдельного подсчёта | `design/bounded_stats.py` |
| <a id="e-0113-180ee298bd"></a>Одиночная проверка двух форматов | `design/check_diagnose.py` |
| <a id="e-0113-0c274938e4"></a>агрегаты | `design/course_geometry.json` |
| <a id="e-0113-d733a439fb"></a>Счётчик | `design/course_geometry.py` |
| <a id="e-0113-749186ed2b"></a>Код | `design/coverage113.py` |
| <a id="e-0113-81025e1961"></a>Разбор поездок 13 новых политик | `design/gap_profiles.json` |
| <a id="e-0113-f0fcf3adf2"></a>задания | `design/i-lessons-01/bank.json` |
| <a id="e-0113-8c13882fd5"></a>проверенная опись | `design/i-lessons-01/receipt.json` |
| <a id="e-0113-afa734531b"></a>Регистрация | `design/i-lessons-01/registration.json` |
| <a id="e-0113-ae0143812b"></a>копия ленты RN49 | `design/j-reference/manifest.json` |
| <a id="e-0113-63ef6f0d08"></a>Статистика по семействам | `design/lengths.json` |
| <a id="e-0113-c8f213e57b"></a>воспроизводимую сводку | `design/lengths.py` |
| <a id="e-0113-82309912a9"></a>технического контроля | `design/relabel_check113.py` |
| <a id="e-0113-9dff707d96"></a>Проверка однократной выдачи | `design/score_checks.py` |
| <a id="e-0113-872abe72a4"></a>Разбиение E-0113-S | `design/split.json` |
| <a id="e-0113-3d8d1ad4bc"></a>Тренер | `follow113.py` |
| <a id="e-0113-fef51eeb01"></a>контроль | `gcheck113.py` |
| <a id="e-0113-bf8d9d986d"></a>оценка | `gscore113.py` |
| <a id="e-0113-908496b00e"></a>Тренер | `gtrain113.py` |
| <a id="e-0113-4fd14594cd"></a>Синтетика | `hcheck113.py` |
| <a id="e-0113-1210b3fc07"></a>Потеря GRPO | `hgrpo113.py` |
| <a id="e-0113-05dc52f955"></a>Проверка | `hproof113.py` |
| <a id="e-0113-137a0610e1"></a>Отбор | `hscore113.py` |
| <a id="e-0113-171ccd09bd"></a>Тренер | `htrain113.py` |
| <a id="e-0113-00715b6d44"></a>линиях | `mix113.py` |
| <a id="e-0113-c3019b3abf"></a>кода D | `mixcheck113.py` |
| <a id="e-0113-548ecc9699"></a>допуска | `mixscore113.py` |
| <a id="e-0113-2ccb44ea2e"></a>Проверка | `practice/course-96201/branch-pairs-1/verified.json` |
| <a id="e-0113-8871644058"></a>Подтверждение | `practice/course-96201/first-hit-v1/verified.json` |
| <a id="e-0113-9ff645735d"></a>Проверка | `practice/course-96202/branch-pairs-1/verified.json` |
| <a id="e-0113-4846687bb4"></a>Подтверждение | `practice/course-96202/first-hit-v1/verified.json` |
| <a id="e-0113-838e93843b"></a>Проверка | `practice/course-96203/branch-pairs-1/verified.json` |
| <a id="e-0113-66dd72b92f"></a>Подтверждение | `practice/course-96203/first-hit-v1/verified.json` |
| <a id="e-0113-aa6e4564c4"></a>Сборщик | `practice113.py` |
| <a id="e-0113-59f051aa10"></a>Тренер | `prefer113.py` |
| <a id="e-0113-5509fd5357"></a>синтетической проверки | `prefercheck113.py` |
| <a id="e-0113-99546fd86d"></a>отбора | `preferscore113.py` |
| <a id="e-0113-8dbe659f54"></a>регистрации | `register113.py` |
| <a id="e-0113-a45b2e7f7a"></a>Контроль обновлений | `reports/bounded-cap-96201.json` |
| <a id="e-0113-30da5bb8fd"></a>Проверка | `reports/bounded-cap-96202.json` |
| <a id="e-0113-d223dbf75e"></a>Проверка | `reports/bounded-cap-96203.json` |
| <a id="e-0113-22e840118b"></a>относительно A | `reports/bounded-cap-probe-a.json` |
| <a id="e-0113-57ed65728b"></a>Покрытие 900 исходных задач learn | `reports/coverage-a.json` |
| <a id="e-0113-45eadd68c2"></a>c-plain-96202 | `reports/diagnose-c-plain-96202.json` |
| <a id="e-0113-42ddfed395"></a>c-plain-96203 | `reports/diagnose-c-plain-96203.json` |
| <a id="e-0113-48f751b73c"></a>c-station-96201 | `reports/diagnose-c-station-96201.json` |
| <a id="e-0113-e497de73fd"></a>cap-96201 | `reports/diagnose-cap-96201.json` |
| <a id="e-0113-7e14515a0f"></a>cap-96202 | `reports/diagnose-cap-96202.json` |
| <a id="e-0113-b70b6f3a10"></a>cap-96203 | `reports/diagnose-cap-96203.json` |
| <a id="e-0113-0b35ad4c06"></a>course-96201 | `reports/diagnose-course-96201.json` |
| <a id="e-0113-dec8d2c1fb"></a>course-96202 | `reports/diagnose-course-96202.json` |
| <a id="e-0113-3b5180a034"></a>course-96203 | `reports/diagnose-course-96203.json` |
| <a id="e-0113-d706df012e"></a>d-exits-96201 | `reports/diagnose-d-exits-96201.json` |
| <a id="e-0113-db29e04f33"></a>d-exits-96202 | `reports/diagnose-d-exits-96202.json` |
| <a id="e-0113-ae26634edf"></a>d-exits-96203 | `reports/diagnose-d-exits-96203.json` |
| <a id="e-0113-719474421f"></a>e-win-96203 | `reports/diagnose-e-win-96203.json` |
| <a id="e-0113-ca710e296d"></a>g-joint-96201 | `reports/diagnose-g-joint-96201.json` |
| <a id="e-0113-da26c5a3c8"></a>g-joint-96202 | `reports/diagnose-g-joint-96202.json` |
| <a id="e-0113-2ff3191175"></a>g-joint-96203 | `reports/diagnose-g-joint-96203.json` |
| <a id="e-0113-a5f319d13e"></a>контроле | `reports/diagnose-j-plain.json` |
| <a id="e-0113-3cb5d84e3d"></a>основной линии | `reports/diagnose-j-transfer.json` |
| <a id="e-0113-c0af578870"></a>5 312 команд RN49 | `reports/j-reference.json` |
| <a id="e-0113-c840e4e768"></a>Офлайн-проверка | `reports/loops-a.json` |
| <a id="e-0113-1be97f8708"></a>Сводка | `reports/success-bank-A.json` |
| <a id="e-0113-e748e310a2"></a>Длинные эпизоды | `reports/tails-course-96201.json` |
| <a id="e-0113-3dca632e5a"></a>Длинные эпизоды | `reports/tails-course-96202.json` |
| <a id="e-0113-c5440ff37c"></a>Длинные поездки | `reports/tails-course-96203.json` |
| <a id="e-0113-d3d4ed37a7"></a>Итоги этапов | `reports/train-course-96201.json` |
| <a id="e-0113-f07f46d995"></a>Итоги этапов | `reports/train-course-96202.json` |
| <a id="e-0113-7a5dcae95e"></a>Этапы | `reports/train-course-96203.json` |
| <a id="e-0113-adc4f7bbd5"></a>первом варианте | `retained-source/24b050d633430d302aef2885b66260ff0699b43fc1ed301199a43373a79eea54/gap_profiles.py` |
| <a id="e-0113-1e9591856a"></a>Снимок исходника | `retained-source/aad3792976209863706f44ef928467458cc4d5dcd7cf0c5934f73ffd18d452be/ccheck113.py` |
| <a id="e-0113-805f7a8eab"></a>ветвь памяти | `spatial113.py` |
| <a id="e-0113-9698cbcfd0"></a>синтетического контроля | `spatialcheck113.py` |
| <a id="e-0113-628c34a8b4"></a>аналитический контроль | `stepcheck113.py` |

## E-0114

Пути от `results/E-0114/`.

| Ссылка в документации | Локальный путь |
|---|---|
| <a id="e-0114-a176e4f9b8"></a>регистрации | `control/P0.md` |
| <a id="e-0114-edc734576f"></a>Протокол T4.46R1 | `control/REVIEW.md` |
| <a id="e-0114-b67a720f5b"></a>резервный способ учёта места | `control/RUNTIME.md` |
| <a id="e-0114-41a4c994f2"></a>Независимо проверенный разбор записей | `control/diagnosis1-alpha.json` |
| <a id="e-0114-e3a9a4b405"></a>разбивке по учебным заданиям | `control/directions-alpha.md` |
| <a id="e-0114-910d129911"></a>опись кода | `control/frozen/r005/pin.json` |
| <a id="e-0114-943e967cc8"></a>54 блока A и пять общих учебных ступеней | `control/learn-coverage-46.json` |
| <a id="e-0114-3a355f2bc8"></a>точные распределения | `control/ledger-alpha-a54.json` |
| <a id="e-0114-037e103f8e"></a>Сводка по 54 блокам | `control/ledger-alpha-a54.md` |
| <a id="e-0114-f683251626"></a>Проверены все 11 кандидатов | `control/ledger-alpha-window1.md` |
| <a id="e-0114-08fe1e4160"></a>одна попытка на каждую карту | `exec/alpha/dev/w1/receipt.json` |
| <a id="e-0114-9f88634ba9"></a>Результат | `exec/alpha/dev/w2/receipt.json` |
| <a id="e-0114-2c7c9517b2"></a>Проверены | `exec/alpha/gates/bank-k/0001.json` |
| <a id="e-0114-c600f71fbf"></a>Учебные части | `exec/alpha/gates/bank-keep/0001.json` |
| <a id="e-0114-da09890a98"></a>подтверждение reviewer | `exec/alpha/gates/fixed-p6/0001.json` |
| <a id="e-0114-9ba70b48aa"></a>Модель | `exec/alpha/gates/new54/0054.json` |
| <a id="e-0114-d1d113cd67"></a>Допуск reviewer | `exec/alpha/gates/nomination-1/0001.json` |
| <a id="e-0114-d3903ca5f3"></a>Номинация | `exec/alpha/gates/nomination-2/0001.json` |
| <a id="e-0114-7ff62a80ea"></a>подтверждение reviewer | `exec/alpha/gates/nomination-3/0001.json` |
| <a id="e-0114-3cd20ba715"></a>Модель | `exec/alpha/gates/old54/0054.json` |
| <a id="e-0114-0e6224b5ff"></a>назначены | `exec/alpha/gates/parent-first/0001.json` |
| <a id="e-0114-3735478bbb"></a>решением по monitor | `exec/alpha/gates/parent-k/0001.json` |
| <a id="e-0114-c1fcb35dd4"></a>проверенной k-pair | `exec/alpha/gates/parent-keep/0001.json` |
| <a id="e-0114-4ed4bc2626"></a>контроле a1 | `exec/alpha/measures/a54/a1/result.json` |
| <a id="e-0114-0e2b01d6cb"></a>Контроль a2 | `exec/alpha/measures/a54/a2/result.json` |
| <a id="e-0114-5fd5ddd296"></a>Контроль a3 | `exec/alpha/measures/a54/a3/result.json` |
| <a id="e-0114-be91788bed"></a>Контроль a4 | `exec/alpha/measures/a54/a4/result.json` |
| <a id="e-0114-9a4d4c1b9f"></a>Контроль a5 | `exec/alpha/measures/a54/a5/result.json` |
| <a id="e-0114-7b60c64422"></a>Контроль a6 | `exec/alpha/measures/a54/a6/result.json` |
| <a id="e-0114-7fb7cb549a"></a>Контроль native | `exec/alpha/measures/a54/native/result.json` |
| <a id="e-0114-b28485b243"></a>C plain | `exec/alpha/measures/c-plain/native/result.json` |
| <a id="e-0114-9d33eb3ec0"></a>D exits | `exec/alpha/measures/d-exits/native/result.json` |
| <a id="e-0114-0d01bbf258"></a>D uniform | `exec/alpha/measures/d-uniform/native/result.json` |
| <a id="e-0114-b28a5a0de7"></a>E win | `exec/alpha/measures/e-win/native/result.json` |
| <a id="e-0114-39ee03cffe"></a>fixed-freeze | `exec/alpha/measures/fixed-freeze/native/result.json` |
| <a id="e-0114-f17d55376f"></a>fixed-last | `exec/alpha/measures/fixed-last/native/result.json` |
| <a id="e-0114-1f9b4c7b41"></a>new-exits | `exec/alpha/measures/new-exits/native/result.json` |
| <a id="e-0114-f21384e152"></a>Результат | `exec/alpha/measures/new54/native/result.json` |
| <a id="e-0114-2f62b04400"></a>old-exits | `exec/alpha/measures/old-exits/native/result.json` |
| <a id="e-0114-7baf15bbab"></a>Контрольная сотня | `exec/alpha/measures/old54/native/result.json` |
| <a id="e-0114-b965f22a60"></a>plain-after | `exec/alpha/measures/plain-after/native/result.json` |
| <a id="e-0114-702190284f"></a>plain-before | `exec/alpha/measures/plain-before/native/result.json` |
| <a id="e-0114-a42c962a17"></a>retry-freeze | `exec/alpha/measures/retry-freeze/native/result.json` |
| <a id="e-0114-35d57e7938"></a>retry-last | `exec/alpha/measures/retry-last/native/result.json` |
| <a id="e-0114-76c45528be"></a>transfer-after | `exec/alpha/measures/transfer-after/native/result.json` |
| <a id="e-0114-94e81e4a27"></a>transfer-before | `exec/alpha/measures/transfer-before/native/result.json` |
| <a id="e-0114-fcb42c4930"></a>банке P1 | `exec/alpha/runs/bank-a54/evidence.json` |
| <a id="e-0114-4c1ee91666"></a>банк D4 | `exec/alpha/runs/bank-new54/evidence.json` |
| <a id="e-0114-c304bfeb70"></a>банк Navigator | `exec/alpha/runs/bank-old54/evidence.json` |
| <a id="e-0114-dbf017a6c3"></a>расписание | `exec/alpha/runs/fixed-p6/evidence.json` |
| <a id="e-0114-8cd0105dbf"></a>регрессия | `exec/alpha/runs/ridge/evidence.json` |
| <a id="e-0114-123b3c63fa"></a>отборе | `exec/alpha/slates/w1.json` |
| <a id="e-0114-46ff775224"></a>Рейтинг | `exec/alpha/slates/w2.json` |
| <a id="e-0114-8bceebef5a"></a>Рейтинг 31 кандидата | `exec/alpha/slates/w3.json` |
| <a id="e-0114-abf1b2138a"></a>Результат проверки | `exec/pilot/runs/negative/results.json` |

## E-0115

Пути от `results/E-0115/`.

| Ссылка в документации | Локальный путь |
|---|---|
| <a id="e-0115-72165a1d4a"></a>r005 | `control/P0.md` |
| <a id="e-0115-8d76841454"></a>Подробности проверки | `control/REVIEW.md` |
| <a id="e-0115-6598a1eecf"></a>K3 | `exec/alpha/gates/bank-k3/0001.json` |
| <a id="e-0115-e14237381f"></a>R3 | `exec/alpha/gates/bank-r3/0001.json` |
| <a id="e-0115-31067df466"></a>решению reviewer | `exec/alpha/gates/nomination-2/0001.json` |
| <a id="e-0115-f28b27d004"></a>подтверждение reviewer | `exec/alpha/gates/nomination-3/0001.json` |
| <a id="e-0115-7eead063cc"></a>Родитель uniform8 | `exec/alpha/gates/start-3/0001.json` |
| <a id="e-0115-396030077a"></a>независимая сверка | `exec/alpha/gates/support-2/0001.json` |
| <a id="e-0115-0dc42e3024"></a>проверенном наборе | `exec/alpha/gates/support-3/0001.json` |
| <a id="e-0115-2423261cb2"></a>Контроль | `exec/alpha/measures/a54/a1/result.json` |
| <a id="e-0115-db5b8dfeb6"></a>Контроль | `exec/alpha/measures/a54/a2/result.json` |
| <a id="e-0115-9a27a2c79a"></a>Контроль | `exec/alpha/measures/a54/a3/result.json` |
| <a id="e-0115-17d8fc93ef"></a>Контроль | `exec/alpha/measures/a54/a4/result.json` |
| <a id="e-0115-4dc54911bc"></a>Контроль | `exec/alpha/measures/a54/a5/result.json` |
| <a id="e-0115-33d1d5b39e"></a>Контроль | `exec/alpha/measures/a54/a6/result.json` |
| <a id="e-0115-4a58c88dd1"></a>Контроль | `exec/alpha/measures/a54/native/result.json` |
| <a id="e-0115-5ba3cd491b"></a>control32 | `exec/alpha/measures/control32/native/result.json` |
| <a id="e-0115-70c6e4552a"></a>control8 | `exec/alpha/measures/control8/native/result.json` |
| <a id="e-0115-113027227f"></a>Оценка D-exits | `exec/alpha/measures/d-exits/native/result.json` |
| <a id="e-0115-2cbb29eb68"></a>fresh32 | `exec/alpha/measures/fresh32/native/result.json` |
| <a id="e-0115-cb11d05e0f"></a>fresh8 | `exec/alpha/measures/fresh8/native/result.json` |
| <a id="e-0115-07ecf834d1"></a>Контроль | `exec/alpha/measures/i-ordered/i1/result.json` |
| <a id="e-0115-b4b73508d3"></a>Контроль | `exec/alpha/measures/i-ordered/i2/result.json` |
| <a id="e-0115-f9cf0f6acb"></a>Контроль | `exec/alpha/measures/i-ordered/i3/result.json` |
| <a id="e-0115-0393fdb1c3"></a>Полная контрольная сотня | `exec/alpha/measures/i-ordered/native/result.json` |
| <a id="e-0115-2d12b40bf7"></a>k-pair на monitor | `exec/alpha/measures/k-pair/native/result.json` |
| <a id="e-0115-6d4b793530"></a>margin32 | `exec/alpha/measures/margin32/native/result.json` |
| <a id="e-0115-d36626172c"></a>margin8 | `exec/alpha/measures/margin8/native/result.json` |
| <a id="e-0115-fcbb5d4fa0"></a>mix32 | `exec/alpha/measures/mix32/native/result.json` |
| <a id="e-0115-80340272c4"></a>next32 | `exec/alpha/measures/next32/native/result.json` |
| <a id="e-0115-cb78c4cd03"></a>old32 | `exec/alpha/measures/old32/native/result.json` |
| <a id="e-0115-2ac8ce7746"></a>old8 | `exec/alpha/measures/old8/native/result.json` |
| <a id="e-0115-b322b38462"></a>prior32 | `exec/alpha/measures/prior32/native/result.json` |
| <a id="e-0115-e542b73f3d"></a>repair32 | `exec/alpha/measures/repair32/native/result.json` |
| <a id="e-0115-dad9eea77b"></a>uniform32 | `exec/alpha/measures/uniform32/native/result.json` |
| <a id="e-0115-651c489b81"></a>uniform8 | `exec/alpha/measures/uniform8/native/result.json` |
| <a id="e-0115-e24d527783"></a>банк | `exec/alpha/runs/bank-a54/evidence.json` |
| <a id="e-0115-c4b6c7f3c4"></a>Итог сбора K1 | `exec/alpha/runs/bank-k1/evidence.json` |
| <a id="e-0115-63dfdb4517"></a>банке K2 | `exec/alpha/runs/bank-k2/evidence.json` |
| <a id="e-0115-a9d1725cb1"></a>Банк R2 | `exec/alpha/runs/bank-r2/evidence.json` |
| <a id="e-0115-0f5b2f90e0"></a>тройки упражнений | `exec/alpha/runs/deck-i/evidence.json` |
| <a id="e-0115-a850a3312c"></a>Состав обучения | `exec/alpha/runs/support-0/support.json` |
| <a id="e-0115-19a5d2474e"></a>Подготовлены | `exec/alpha/runs/support-1/support.json` |
| <a id="e-0115-8971522dde"></a>Состав по картам | `exec/alpha/runs/support-2/support.json` |
| <a id="e-0115-ff57d29540"></a>Решение первого окна | `exec/alpha/slates/w1.json` |
| <a id="e-0115-cbe2b2d0c6"></a>рейтингу 11 кандидатов | `exec/alpha/slates/w2.json` |
| <a id="e-0115-b8258d470f"></a>Отбор третьего окна | `exec/alpha/slates/w3.json` |

## E-0116

Пути от `results/E-0116/`.

| Ссылка в документации | Локальный путь |
|---|---|
| <a id="e-0116-3e966f3b5b"></a>Опись и устройство ввода | `control/P0.md` |
| <a id="e-0116-95efe2cc21"></a>long | `exec/alpha/checks/equal54/30-38/verified.json` |
| <a id="e-0116-f3b78321bc"></a>Физика | `exec/alpha/checks/i-ordered/0-1/verified.json` |
| <a id="e-0116-9f816fc03c"></a>Физика | `exec/alpha/checks/i-ordered/1-2/verified.json` |
| <a id="e-0116-fcd475e2b9"></a>Физика | `exec/alpha/checks/i-ordered/2-3/verified.json` |
| <a id="e-0116-3018a44d0c"></a>Физика | `exec/alpha/checks/i-ordered/3-4/verified.json` |
| <a id="e-0116-31ab07cb23"></a>Решение по 54-му блоку | `exec/alpha/gates/a54/0054.json` |
| <a id="e-0116-3c3b638d79"></a>допуск | `exec/alpha/gates/choice-a/0001.json` |
| <a id="e-0116-1cfd76d7e3"></a>Проверка 512 обновлений | `exec/alpha/gates/d-exits/0001.json` |
| <a id="e-0116-df4811c8ad"></a>Независимая сверка | `exec/alpha/gates/deck-i/0001.json` |
| <a id="e-0116-92a74653ed"></a>Решение по 54-му блоку | `exec/alpha/gates/equal54/0054.json` |
| <a id="e-0116-9bf7d3fcf9"></a>Снимок | `exec/alpha/gates/i-ordered/0001.json` |
| <a id="e-0116-abca97ff7b"></a>Снимок | `exec/alpha/gates/i-ordered/0002.json` |
| <a id="e-0116-0a1044bc43"></a>Снимок | `exec/alpha/gates/i-ordered/0003.json` |
| <a id="e-0116-d9c7174181"></a>Снимок | `exec/alpha/gates/i-ordered/0004.json` |
| <a id="e-0116-8501937219"></a>Состояние | `exec/alpha/gates/k-pair/0001.json` |
| <a id="e-0116-f1ff413fc6"></a>Решение по 22-му блоку | `exec/alpha/gates/plain22/0022.json` |
| <a id="e-0116-7772f23a12"></a>тех же 100 картах monitor | `exec/alpha/measures/a54/native/result.json` |
| <a id="e-0116-2945bc758c"></a>№ 10 · control8 | `exec/alpha/measures/control8/native/result.json` |
| <a id="e-0116-105b3c9a0d"></a>Monitor | `exec/alpha/measures/d-exits/native/result.json` |
| <a id="e-0116-50b59e5a15"></a>a1 | `exec/alpha/measures/equal54/a1/result.json` |
| <a id="e-0116-bdbbd7f885"></a>equal54 на a2 | `exec/alpha/measures/equal54/a2/result.json` |
| <a id="e-0116-474b8a4e44"></a>100 исходных картах monitor | `exec/alpha/measures/equal54/native/result.json` |
| <a id="e-0116-dac53dd7ca"></a>№ 9 · fresh8 | `exec/alpha/measures/fresh8/native/result.json` |
| <a id="e-0116-8ec79f0d88"></a>Контроль | `exec/alpha/measures/i-ordered/i1/result.json` |
| <a id="e-0116-0b35e94357"></a>Контроль | `exec/alpha/measures/i-ordered/i2/result.json` |
| <a id="e-0116-bb08166dcf"></a>Контроль | `exec/alpha/measures/i-ordered/i3/result.json` |
| <a id="e-0116-bb4182b2dd"></a>Контроль | `exec/alpha/measures/i-ordered/native/result.json` |
| <a id="e-0116-87c0b4d6ef"></a>Контроль | `exec/alpha/measures/k-pair/native/result.json` |
| <a id="e-0116-37e1fff8a4"></a>№ 12 · margin8 | `exec/alpha/measures/margin8/native/result.json` |
| <a id="e-0116-34a9359f9e"></a>№ 16 · mix8 | `exec/alpha/measures/mix8/native/result.json` |
| <a id="e-0116-2e6b3e4fe9"></a>№ 14 · next8 | `exec/alpha/measures/next8/native/result.json` |
| <a id="e-0116-712a0975dc"></a>№ 8 · old8 | `exec/alpha/measures/old8/native/result.json` |
| <a id="e-0116-f603784713"></a>Первые сервисные задачи | `exec/alpha/measures/plain22/a3/result.json` |
| <a id="e-0116-f805b839ec"></a>№ 13 · prior8 | `exec/alpha/measures/prior8/native/result.json` |
| <a id="e-0116-a132b7ccda"></a>№ 15 · repair8 | `exec/alpha/measures/repair8/native/result.json` |
| <a id="e-0116-4b35cdfd42"></a>a1 | `exec/alpha/measures/sample14/a1/result.json` |
| <a id="e-0116-5db9bdd620"></a>a2 | `exec/alpha/measures/sample14/a2/result.json` |
| <a id="e-0116-af992b96da"></a>№ 17 · slow8 | `exec/alpha/measures/slow8/native/result.json` |
| <a id="e-0116-ebe3735c25"></a>№ 11 · uniform8 | `exec/alpha/measures/uniform8/native/result.json` |
| <a id="e-0116-4cacb86f5b"></a>Регистрация | `exec/alpha/runs/a54/registration.json` |
| <a id="e-0116-fdec52a191"></a>Учебные примеры | `exec/alpha/runs/bank-a54/evidence.json` |
| <a id="e-0116-ba79f46c92"></a>Банк K1 | `exec/alpha/runs/bank-k1/evidence.json` |
| <a id="e-0116-9dde3c4bee"></a>Банк K2 | `exec/alpha/runs/bank-k2/evidence.json` |
| <a id="e-0116-2d399e3ff2"></a>Банк K3 | `exec/alpha/runs/bank-k3/evidence.json` |
| <a id="e-0116-091b70d445"></a>Банк R2 | `exec/alpha/runs/bank-r2/evidence.json` |
| <a id="e-0116-bcd3531aa9"></a>Настройки | `exec/alpha/runs/d-exits/registration.json` |
| <a id="e-0116-5400211d62"></a>Порядок учебных заданий | `exec/alpha/runs/deck-i/evidence.json` |
| <a id="e-0116-e4303aafe8"></a>Регистрация | `exec/alpha/runs/equal54/registration.json` |
| <a id="e-0116-e9f5f8bc42"></a>Регистрация | `exec/alpha/runs/plain22/registration.json` |
| <a id="e-0116-beb0f23a47"></a>списки карт | `exec/alpha/runs/support-1/support.json` |
| <a id="e-0116-1685e3aede"></a>списки карт | `exec/alpha/runs/support-2/support.json` |
| <a id="e-0116-04910ab11c"></a>списки карт | `exec/alpha/runs/support-3/support.json` |
| <a id="e-0116-c94f5d3ca7"></a>Рейтинг | `exec/alpha/slates/w1.json` |
| <a id="e-0116-f0a199df32"></a>Рейтинг | `exec/alpha/slates/w2.json` |
| <a id="e-0116-f4b69e240d"></a>Рейтинг | `exec/alpha/slates/w3.json` |
| <a id="e-0116-e1a5b6f50a"></a>16 технических поездок | `exec/pilot/checks/continuous/0-2/technical.json` |
| <a id="e-0116-dce9159c37"></a>Проверка физики | `exec/pilot/checks/continuous/0-2/verified.json` |
| <a id="e-0116-2ead301b79"></a>Разбиение | `exec/pilot/data/roster.json` |
| <a id="e-0116-f7ae4f354c"></a>Проверка восстановления на копиях | `exec/pilot/runs/negative/results.json` |
| <a id="e-0116-1c926d0e9f"></a>Физика 900 задач | `exec/pilot/verification/physics.json` |
| <a id="e-0116-e6ca906b03"></a>Среда | `exec/trial/preflight/env.json` |
| <a id="e-0116-0f522e58bd"></a>Синтетические проверки | `exec/trial/preflight/synthetic.json` |

## E-0117

Пути от `results/E-0117/`.

| Ссылка в документации | Локальный путь |
|---|---|
| <a id="e-0117-a2eeb5640d"></a>контроль запусков | `control/REVIEW.md` |
| <a id="e-0117-ce9f3392d2"></a>Команды и решения reviewer | `control/REVIEW.md#22122026` |
| <a id="e-0117-4dec5e6623"></a>Независимая диагностика по записям monitor | `control/diagnostics/README.md` |
| <a id="e-0117-986f679c6b"></a>Проверка раннего отбора | `control/diagnostics/early-coverage.md` |
| <a id="e-0117-993f48b507"></a>Разбор R1 на 900 учебных картах | `control/diagnostics/probe-coverage.md` |
| <a id="e-0117-e07588894c"></a>последний допуск | `exec/alpha/gates/a54/0054.json` |
| <a id="e-0117-e6e8b32ebf"></a>Контроль веса и бюджета | `exec/alpha/gates/i-ordered/0004.json` |
| <a id="e-0117-2871bac3eb"></a>независимое решение reviewer | `exec/alpha/gates/nomination-1/0001.json` |
| <a id="e-0117-3589756df0"></a>Независимая проверка | `exec/alpha/gates/nomination-2/0001.json` |
| <a id="e-0117-c8c2de0f8c"></a>независимая проверка | `exec/alpha/gates/nomination-3/0001.json` |
| <a id="e-0117-38f100d98e"></a>контроль № 1 | `exec/alpha/measures/a54/native/result.json` |
| <a id="e-0117-611c9fec91"></a>Итоговое измерение № 3 | `exec/alpha/measures/i-ordered/native/result.json` |
| <a id="e-0117-92f844cfd7"></a>Сбор K | `exec/alpha/runs/bank-k1/evidence.json` |
| <a id="e-0117-f95769e90f"></a>Сбор R | `exec/alpha/runs/bank-r1/evidence.json` |
| <a id="e-0117-c40baf2a5a"></a>№ 2 d-exits | `exec/alpha/runs/d-exits/registration.json` |
| <a id="e-0117-4c2fcfd79b"></a>Порядок и опись | `exec/alpha/runs/deck-i/evidence.json` |
| <a id="e-0117-33f23cfcca"></a>№ 3 i-ordered | `exec/alpha/runs/i-ordered/registration.json` |
| <a id="e-0117-19ddbebf66"></a>Совместный отбор | `exec/alpha/runs/support-1/support.json` |
| <a id="e-0117-52d3cec8c5"></a>Рейтинг | `exec/alpha/slates/w1.json` |
| <a id="e-0117-e7121f69e9"></a>рейтинге двенадцати политик | `exec/alpha/slates/w2.json` |
| <a id="e-0117-02b9889a0a"></a>Рейтинг 16 кандидатов | `exec/alpha/slates/w3.json` |

## E-0118

Пути от `results/E-0118/`.

| Ссылка в документации | Локальный путь |
|---|---|
| <a id="e-0118-c4bb8abf8b"></a>Решение reviewer | `exec/alpha/gates/nomination-1/0001.json` |
| <a id="e-0118-0948578126"></a>Решение reviewer | `exec/alpha/gates/nomination-2/0001.json` |
| <a id="e-0118-020060c1ac"></a>Решение reviewer | `exec/alpha/gates/nomination-3/0001.json` |
| <a id="e-0118-9d4ee48aba"></a>№ 1, direction | `exec/alpha/measures/a54/native/result.json` |
| <a id="e-0118-8ead453d75"></a>card-ce | `exec/alpha/measures/card-ce/native/result.json` |
| <a id="e-0118-8957d727a4"></a>card-mix | `exec/alpha/measures/card-mix/native/result.json` |
| <a id="e-0118-4b3656f1b1"></a>card-pair | `exec/alpha/measures/card-pair/native/result.json` |
| <a id="e-0118-ac860db948"></a>№ 2 d-exits | `exec/alpha/measures/d-exits/native/result.json` |
| <a id="e-0118-f5f4a57276"></a>e-full | `exec/alpha/measures/e-full/native/result.json` |
| <a id="e-0118-6208eaeb77"></a>e-plain | `exec/alpha/measures/e-plain/native/result.json` |
| <a id="e-0118-e005e2eadc"></a>e-tail | `exec/alpha/measures/e-tail/native/result.json` |
| <a id="e-0118-fb4332c1b0"></a>family-ce | `exec/alpha/measures/family-ce/native/result.json` |
| <a id="e-0118-0fd2319228"></a>family-mix | `exec/alpha/measures/family-mix/native/result.json` |
| <a id="e-0118-17a405711c"></a>family-pair | `exec/alpha/measures/family-pair/native/result.json` |
| <a id="e-0118-9f02b2bed0"></a>№ 3 i-ordered | `exec/alpha/measures/i-ordered/native/result.json` |
| <a id="e-0118-62d58471cb"></a>m-full | `exec/alpha/measures/m-full/native/result.json` |
| <a id="e-0118-aa665ce6f4"></a>m-plain | `exec/alpha/measures/m-plain/native/result.json` |
| <a id="e-0118-4bba643e70"></a>m-tail | `exec/alpha/measures/m-tail/native/result.json` |
| <a id="e-0118-4a9e7c637a"></a>plain-base | `exec/alpha/measures/plain-base/native/result.json` |
| <a id="e-0118-08e0d2a38d"></a>plain-post | `exec/alpha/measures/plain-post/native/result.json` |
| <a id="e-0118-ad8757fa20"></a>tail-base | `exec/alpha/measures/tail-base/native/result.json` |
| <a id="e-0118-191c3d8c18"></a>tail-post | `exec/alpha/measures/tail-post/native/result.json` |
| <a id="e-0118-1e096028d2"></a>банк D | `exec/alpha/runs/bank-a54/evidence.json` |
| <a id="e-0118-b08918b5a0"></a>№ 2 d-exits | `exec/alpha/runs/d-exits/registration.json` |
| <a id="e-0118-c78da9c2c7"></a>трёх ступенях | `exec/alpha/runs/deck-i/evidence.json` |
| <a id="e-0118-25a8b6d3f7"></a>№ 3 i-ordered | `exec/alpha/runs/i-ordered/registration.json` |
| <a id="e-0118-dc284e3102"></a>Состав учебных примеров | `exec/alpha/runs/support-1/support.json` |
| <a id="e-0118-5223a8a7f7"></a>Состав учебных примеров | `exec/alpha/runs/support-2/support.json` |
| <a id="e-0118-f36bc8fb6f"></a>Состав учебных примеров | `exec/alpha/runs/support-3/support.json` |
| <a id="e-0118-70827dd3db"></a>Рейтинг monitor | `exec/alpha/slates/w1.json` |
| <a id="e-0118-de0953b3dc"></a>Рейтинг monitor | `exec/alpha/slates/w2.json` |
| <a id="e-0118-e51c206cbe"></a>Рейтинг monitor | `exec/alpha/slates/w3.json` |

## E-0119

Пути от `results/E-0119/`.

Используйте [подтверждённую границу G39](E-0119-spatial.md#как-продолжить) и проверяйте поколение целиком до любого продолжения.

| Ссылка в документации | Локальный путь |
|---|---|
| <a id="e-0119-449ddc81f4"></a>Журнал reviewer | `control/REVIEW.md` |
