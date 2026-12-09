# Документация проекта

[Текущее состояние и результаты](status.md) · [Запуск и просмотр поездки](../README.md) · [Журнал новых экспериментов](experiments/journal.md) · [Реестр опытов с автоматом](experiments/README.md#реестр) · [Рукопись ICIICE 2027, рисунки и требования](../Articles/Scopus_template/README.md)

## RL-навигация со скрытыми запасами

| Что нужно найти | Где смотреть |
|---|---|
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
