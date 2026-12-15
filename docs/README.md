# Документация проекта

[Текущее состояние и результаты](status.md) · [Запуск и просмотр поездки](../README.md) · [Журнал новых экспериментов](experiments/journal.md) · [Реестр опытов с автоматом](experiments/README.md#реестр) · [Рукопись ICIICE 2027, рисунки и требования](../Articles/Scopus_template/README.md)

## RL-навигация со скрытыми запасами

**E-0103 завершена.** [50/100 на dev E-0018](experiments/E-0103-grpo-family.md#итог-фазы-221) · [Выводы по темам](experiments/E-0103-grpo-family.md#выводы-по-темам) · [Восемь пунктов ревью 15 декабря](experiments/E-0103-grpo-family.md#проверка-после-ревью-15-декабря) · [Журнал RL](experiments/journal.md#ночная-серия-семейства-grpo-e-0103)

| Что нужно найти | Где смотреть |
|---|---|
| Как проверить результат из архива и что нужно для продолжения обучения | [Состав файлов](experiments/E-0103-grpo-family.md#что-нужно-для-проверки-и-продолжения) · [Сверка M1–M5](../results/E-0103/review-20261215/verification.json) · [Команды проверок](../results/E-0103/README.md#проверки-без-обучения) · [Ревью 12 декабря](experiments/E-0103-grpo-family.md#проверка-после-ревью-12-декабря) |
| Как достигнуты 50 финишей | [Разбор](experiments/E-0103-grpo-family.md#как-получены-50-финишей) · [Четыре маршрута на схеме](../results/E-0103/service-followup/goal221/routes.svg) · [Итоговые веса](../results/E-0103/runs/grpo-g4-axisstart49-east128-0-s95002-elite-transfer/1024/weights.pt) · [Проверка всех команд](../results/E-0103/service-followup/goal221/online.json) |
| Где измерили 50/100, 57 финишей и 52 зачёта, 29/100 | [Назначение выборок](experiments/E-0103-grpo-family.md#итог-фазы-221) · [Шесть навыков](experiments/E-0103-grpo-family.md#финиши-и-зачёты-на-шести-этапах) · [Пять сетей на dev и diverse v2](experiments/E-0103-grpo-family.md#проверка-пяти-моделей-15-декабря) |
| Где агент теряет финиш при обязательном сервисе | [Разбор A–D на dev](../results/E-0103/service-diagnosis-dev-20261215/README.md) · [425 поездок](../results/E-0103/service-diagnosis-dev-20261215/required-dev.csv) |
| Какие проверки предложены после серии | [Гипотезы по Kaggle](experiments/E-0103-grpo-family.md#что-предложено-проверить-после-серии) · [План лаборатории](../../../pers_projects/Codex_research_lab/projects/blind-navigation-cnn-rl/night-plan-grpo-family.md#шаг-4-как-отделить-эффект-метода-от-подачи-карт) |
| Как проверить результат dev | [Команда для CPU](experiments/E-0103-grpo-family.md#как-воспроизвести-50-финишей) · [Завершение серии](experiments/E-0103-grpo-family.md#точка-продолжения) · [Материалы E-0103](../results/E-0103/README.md) |
| Как сравнивали GRPO, LLDS, SAPO, GSPO, DCPO и DAPO | [Исходные веса и размер группы](experiments/E-0103-grpo-family.md#что-показали-сравнения) · [Удержание 49 финишей](experiments/E-0103-grpo-family.md#как-шесть-методов-удерживают-49-финишей) |
| Что дала подготовка и сколько финишей добавил RL | [Пары до и после RL на dev](../results/E-0103/service-followup/README.md#что-дало-продолжение-rl) · [Нужен ли поворот до появления сервиса](experiments/E-0103-grpo-family.md#когда-учить-повороту-к-сервису) |
| Как сравнивали размер группы и число учебных карт | [Шесть методов и охват стартов](experiments/E-0103-grpo-family.md#сколько-карт-видят-разные-методы) · [Что меняет поворот карты](experiments/E-0103-grpo-family.md#как-влияет-поворот-учебной-карты) |
| Как перешли от 48 к 49 финишам на dev | [Новая победа](experiments/E-0103-grpo-family.md#как-получены-49-финишей) · [Сравнение команд и зачётов навыков](experiments/E-0103-grpo-family.md#чем-различаются-модели-с-48-финишами) · [Расходы по фазам](../results/E-0103/service-followup/README.md#сверка-расходов) |
| Как проверили выбор поворота к станции и возврат | [Обязательные и лишние заезды](experiments/E-0103-grpo-family.md#что-изменилось-после-обучения-заездам) · [Поведение на этапе 4](experiments/E-0103-grpo-family.md#сервисы-и-передача-управления) · [Фаза 63, порядок обучения](../results/E-0103/service-stage/README.md) · [Фаза 64, новые карты и проверка навыка](../results/E-0103/service-skills-v1/README.md) · [Шесть примеров на схеме](../results/E-0103/service-skills-v1/examples.svg) |
| Что изменил пересчёт учебных поездок | [Короткие карты E-0101 и E-0102](experiments/E-0102-grpo-init.md#зачёт-укороченных-карт) · [Начальные веса и перемешивание карт в E-0098](experiments/E-0098-finish-loss.md#условия-повторения) |
| Какую оценку GRPO получил с нуля и с весами SARSA, на какой сотне действует порог 50/100 | [Выборки и результаты E-0102](experiments/E-0102-grpo-init.md#выборки-и-результаты) |
| Какие ошибки исправили после сравнения GRPO и какие результаты проверили повторно | [Ревью после E-0102](experiments/journal.md#ревью-после-e-0102) |
| На каком этапе остановился курс, как GRPO проходил шесть навыков и какой эталон длины исправили после обучения | [Результаты E-0101](experiments/E-0101-sarsa-to-50.md) · [GRPO по этапам](experiments/E-0101-sarsa-to-50.md#результат-grpo) · [Исправления по ревью](experiments/E-0101-sarsa-to-50.md#исправления-после-обучения) |
| Когда повторять трудную учебную карту, увеличивать выборку или переходить к следующему навыку | [Правило выбора D-0013](decisions/0013-sarsa-training-maps.md) · [Сравнение на открытых полях E-0099](experiments/E-0099-sarsa-retry-size.md) |
| Что получает RL-политика на каждом ходу и как среда учитывает расход и обслуживание | [Девять полей BlindView](architecture.md#что-видит-rl-политика) · [Порядок шага](architecture.md#порядок-шага) |
| Как устроена CNN и чему учили агента на каждом этапе | [Входы и схема Navigator](architecture.md#как-navigator-выбирает-ход) · [Карты и критерии шести этапов E-0095](../../../pers_projects/Codex_research_lab/projects/blind-navigation-cnn-rl/curriculum-design.md) |
| Как прошли отбор и зачёт пяти алгоритмов E-0095 | [Сравнение алгоритмов](experiments/E-0095-curriculum-rl.md) · [Все 80 конфигураций и веса](../results/E-0095/result.md) · [Журнал по алгоритмам](experiments/journal.md#поэтапное-обучение-rl) |
| Как подбирали штраф в E-0094 и где приостановили серию | [Карточка E-0094](experiments/E-0094-cnn-rl.md) · [Результаты и траектории](../results/E-0094/result.md) · [Контрольная точка](../../../pers_projects/Codex_research_lab/projects/blind-navigation-cnn-rl/work/director-checkpoint.md) · [Журнал E-0094](experiments/journal.md#запуски-новой-серии) |
| Где найти результаты трёх исторических зачётов V01–V03 | [Серия E-0020](../results/E-0020/README.md) |
| Какие близкие методы изучены, что видели агенты и как проверяли перенос | [Обзор первичных работ E-0019](../results/E-0019/literature.md) · [Первый исследовательский проход](../results/E-0019/README.md) |

## Навигационные карты для обучения

В E-0095 из 1000 карт банка 900 отведены для обучения, 100 — для проверки шести навыков. В E-0094 все 1000 карт другого банка, E-0093, были учебными. Обе серии использовали отдельные сотни для отбора кандидатов (E-0018) и для зачёта замороженных весов (E-0020). [Разбиение E-0095](../results/E-0095/data/manifest.json) · [Состав и проверка E-0093](experiments/E-0093-train-1000.md) · [Манифест E-0093](../results/E-0093/data/manifest.json)

Как устроены десять семейств, показано на примерах E-0018. T02 — дополнительный учебный банк для отдельно назначенных опытов. [Справочник семейств](../results/E-0018/training-maps.md) · [Исторический опыт E-0018](../results/E-0018/README.md) · [Допуск T02](../results/E-0020/train-t02/admitted-train.json)

## Дискретный автомат

| Что нужно найти | Где смотреть |
|---|---|
| Какие 100 карт составляют итоговый тест, где автомат доехал и какой ход привёл к каждому поражению | [Состав и атлас diverse v2](../results/diverse-maps-100/README.md) · [Результаты по семействам](../results/diverse-maps-100/junction-spare.md) · [Разбор ошибок](../results/diverse-maps-100/failures.md) |
| Как действует итоговый `junction-spare`, на каких картах помогло изменение и где остались отказы | [Схемы трёх режимов и пример поездки](architecture.md#как-работает-junction-spare) · [Дневник E-0017](../results/E-0017/iteration-journal.md) · [Все 57 потомков и сравнения с родителями](../results/E-0017/iteration-journal.md#реестр-полных-поездок) |
| Как изменились результаты при переходе к потере исправности через ход и откуда взят корень E-0017 | [Решение D-0011](decisions/0011-health-period.md) · [Десять прежних автоматов на новой физике](../results/E-0010/two-step/report.md) · [Семь адаптированных правил](../results/E-0010/two-step/adapted.md) |
| Где описаны итерации при прежней физике, когда оба ресурса убывали каждый ход | [Дневник E-0010](experiments/E-0010-lineage.md) · [Результаты 177 серий](experiments/E-0010-results.md) · [Ранний дневник Frontier](../results/ARC-dot/source/ARC-frontier-auto/frontier-iteration-log.md) |
| Почему базовым автоматом выбран `frontier-reserve` и на каких дорогах он теряет финиш | [Решение о базовой версии](decisions/0010-frontier-reserve.md) · [Разбор отказов E-0008](experiments/E-0008-audit.md) |
| Как исходный робот выбирал между целью, заправкой и ремонтом | [Правила пилота](decisions/0008-maze-pilot.md#переходы-автомата) · [Контрольные уровни 07–10](decisions/0008-maze-pilot.md#дополнительные-уровни-0710) · [Ресурсный автомат E-0002](experiments/E-0002-automaton.md) |

## Постановка и устройство робота

- [Требования к исследованию](project.md) · [Термины](glossary.md) · [Принятые решения](decisions/README.md) · [Открытые вопросы](questions.md)
- [Наблюдение, память клеток и шаг среды](architecture.md) · [Варианты A–D](concepts/simulation-options.md) · [Граница среды и аппарата принятия решений](concepts/memory-and-decision-boundary.md)
- [Библиотека Core и Related](../Articles/README.md) · [Синтез литературы](../Articles/main_ideas.md)

## Сопровождение исследования

[Порядок работы](workflow.md) · [Журнал](journal.md) · [Этапы исследования](roadmap.md) · [Планы задач](tasks/README.md) · [Шаблон решения](templates/decision.md) · [Шаблон задачи](templates/task.md) · [Шаблон эксперимента](templates/experiment.md) · [Основания структуры](documentation-sources.md) · [Инструкции проекта](../AGENTS.md)

[Архив прежних экспериментов с RL](../RL_exps_prev/README.md)
