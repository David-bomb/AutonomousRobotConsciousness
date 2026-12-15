"""Негативные проверки отчёта. Изменяем текст только в оперативной памяти."""
from unittest.mock import patch

import service_docs_audit as t


def main():
    original = t.text
    cases = [
        (t.REPORT, "восток на трёх картах, север на двух", "восток на двух картах, север на трёх", t.check_target221),
        (t.EXP/"E-0103-journal-20261215.md", "Фаза 221 завершена по достижении цели.", "Фаза 221 прервана.", t.check_queue),
        (t.FOLLOWUP/'README.md', ' | 1149 | 36 |', ' | 1024 | 36 |', t.check_transfer),
        (t.REPORT, '| 561 | 474 | 335 | 233 | 35 | 19 |', '| 561 | 474 | 335 | 233 | 35 | 20 |', t.check_cohorts),
        (t.EXP/"E-0103-journal-20261214.md", "**14 декабря, 23:40 МСК.", "**14 декабря, 23:41 МСК.", t.check_queue),
        (t.REPORT, "| 368 | 333 | 225 | 182 | 58 | 33 |", "| 368 | 333 | 225 | 181 | 58 | 33 |", t.check_cohorts),
        (t.HERE/"short-detours-v2/README.md", "| 26 | 100 | 24 | 250 |", "| 25 | 101 | 24 | 250 |", t.check_short_decks),
        (t.HERE/"short-detours-v2/README.md", "| 29 | 15 (10) |", "| 29 | 16 (10) |", t.check_short_decks),
        (t.REPORT, "| 391 | 27 | 55 | 38 | 38 | 37 |", "| 391 | 27 | 55 | 38 | 38 | 38 |", t.check_guard),
        (t.REPORT, "| 204 | 20 | 48 | 42 | 42 | 42 |", "| 205 | 20 | 48 | 42 | 42 | 42 |", t.check_guard),
        (t.REPORT, "| 63 / 192 | 83 / 384 |", "| 63 / 192 | 84 / 384 |", t.check_group201),
        (t.REPORT, "| 57 / 60 | 2 | 2 | 0 / 186 |", "| 57 / 60 | 1 | 2 | 0 / 186 |", t.check_group201),
        (t.REPORT, "| 82 / 256 | 123 / 512 |", "| 82 / 256 | 124 / 512 |", t.check_group197),
        (t.REPORT, "| 75 / 80 | 3 | 3 | 4 / 246 |", "| 75 / 80 | 3 | 4 | 4 / 246 |", t.check_group197),
        (t.REPORT, "| 21 | 5 | 43 | 9 | 10 | 0 |", "| 21 | 5 | 43 | 9 | 9 | 1 |", t.check_first_repeat),
        (t.REPORT, "| 21 | 5 | 43 | 9 | 8 | 2 |", "| 21 | 5 | 43 | 9 | 7 | 3 |", t.check_first_repeat),
        (t.REPORT, "| 179 / 832 | 70 / 116 | 1 | 2 |", "| 179 / 832 | 71 / 116 | 1 | 2 |", t.check_greedy_recall),
        (t.REPORT, "| 135 / 544 | 66 / 112 | 0 | 2 |", "| 135 / 544 | 66 / 112 | 1 | 2 |", t.check_greedy_recall),
        (t.REPORT, "| 47 | 582 | 526 | 5 | 1 |", "| 47 | 582 | 526 | 6 | 1 |", t.check_coverage),
        (t.REPORT, "| 46 | 678 | 601 | 16 | 7 |", "| 46 | 678 | 601 | 16 | 6 |", t.check_coverage),
        (t.REPORT, "| 1644 | 129 / 411 | 0,3913 |", "| 1644 | 129 / 411 | 0,3912 |", t.check_recall),
        (t.REPORT, "| 1076 | 108 / 269 | 0,3266 |", "| 1076 | 108 / 270 | 0,3266 |", t.check_recall),
        (t.REPORT, "| 139 | 115 | 87 | 69 | 65 | 34 |", "| 139 | 139 | 87 | 69 | 65 | 34 |", t.check_cohorts),
        (t.REPORT, "| 50 | 50 | 37 | 26 | 80 | 39 |", "| 50 | 50 | 37 | 26 | 80 | 40 |", t.check_cohorts),
        (t.REPORT, '| 128 | 25 | 26 | 51 | 2 | 46 |', '| 128 | 25 | 26 | 51 | 2 | 47 |', t.check_service_order),
        (t.REPORT, '| 256 | 28 | 31 | 59 | 0 | 36 |', '| 256 | 29 | 30 | 59 | 0 | 36 |', t.check_service_order),
        (t.REPORT, '| 44 | 47 / 46 | 47 / 47 | 2 |', '| 44 | 47 / 46 | 47 / 47 | 3 |', t.check_cycle_comparison),
        (t.REPORT, '| 66 | 48 / 46 | 47 / 48 | 3 |', '| 66 | 48 / 47 | 47 / 48 | 3 |', t.check_cycle_comparison),
        (t.REPORT, '| 9 | 19 | 28 | 56 | 1 | 36 |', '| 9 | 20 | 27 | 56 | 1 | 36 |', t.check_service_table),
        (t.REPORT, 'Объезд из 8 | Dev из 100', 'Объезд из 10 | Dev из 100', t.check_service_table),
        (t.FOLLOWUP/'README.md', '| 176 | 56 связей', '| 175 | 56 связей', t.check_transfer),
        (t.FOLLOWUP/'README.md', 'Продолжение из фазы 141 | GSPO', 'Продолжение из фазы 141 | GRPO', t.check_transfer),
        (t.FOLLOWUP/'README.md', '../turntune48/eachnativefull/16/summary.json', '../drop48/minus50/0/summary.json', t.check_transfer),
        (t.FOLLOWUP/'README.md', '| 1151 | 36 |', '| 1151 | 34 |', t.check_transfer),
        (t.FOLLOWUP/'README.md', '| 8192 | 74 |', '| 8193 | 74 |', t.check_transfer),
        (t.REPORT, "| 177 478 |", "| 177 479 |", t.check_comparisons),
        (t.REPORT, "| 373 | 373 | 369 | 365 | 244 | 485 |", "| 373 | 373 | 369 | 365 | 245 | 485 |", t.check_diagnostics),
        (t.REPORT, "| Обеими | 38 | 38 | 4 | 12 | 5 | 17 |", "| Обеими | 38 | 38 | 4 | 11 | 6 | 17 |", t.check_diagnostics),
        (t.REPORT, "| 19 | 4 | 9 | 0 | 78 | 58 | 29 |", "| 18 | 4 | 9 | 0 | 78 | 58 | 29 |", t.check_diagnostics),
        (t.REPORT, "| 15 | 65 | 47 | 15 | 12 |", "| 15 | 65 | 48 | 15 | 12 |", t.check_diagnostics),
        (t.REPORT, "| 1 | 45 | 104 | 35 | 16 |", "| 1 | 45 | 104 | 36 | 15 |", t.check_diagnostics),
        (t.REPORT, "| 9/62 | 53 | 17 | 5 | 17 | 4 |", "| 9/62 | 53 | 17 | 5 | 16 | 4 |", t.check_diagnostics),
        (t.REPORT, "| Топливо | 334 | 103 |", "| Топливо | 335 | 103 |", t.check_diagnostics),
        (t.REPORT, "| Помогла одна замена | 17 | 12 | 17 |", "| Помогла одна замена | 18 | 12 | 16 |", t.check_required_comparison),
        (t.REPORT, "| Постепенное усложнение | 17 | 5 | 0 | 22 | 4 |", "| Постепенное усложнение | 17 | 5 | 0 | 22 | 3 |", t.check_required_comparison),
        (t.REPORT, "| GSPO | 6 | 4 | 31 135 |", "| GSPO | 5 | 5 | 31 135 |", t.check_retention),
        (t.REPORT, "| 23 / 48 | 622 |", "| 24 / 48 | 622 |", t.check_retention),
        (t.REPORT, "| 75 % | 11 | 1 | 5 | 5 |", "| 75 % | 11 | 1 | 6 | 5 |", t.check_diagnostics),
        (t.REPORT, "| 25 % | 0 | 0 | 0 | 10 |", "| 50 % | 0 | 0 | 0 | 10 |", t.check_diagnostics),
        (t.REPORT, "| 313 | 27 / 16 | 127 |", "| 313 | 28 / 17 | 127 |", t.check_first_action),
        (t.REPORT, "| 313 | 11 / 0 | 49 |", "| 313 | 11 / 0 | 50 |", t.check_first_action),
        (t.REPORT, "48¹ → 47", "48 → 47", t.check_comparisons),
        (t.REPORT, "| 8 → 25–26 |", "| 8 → 24–26 |", t.check_comparisons),
        (t.REPORT, "| 8 → 25–26 | 47 → 46 |", "| 8 → 25–26 | 47 → 47 |", t.check_comparisons),
        (t.REPORT, "| GRPO | LLDS | SAPO | GSPO | DCPO | DAPO |", "| GRPO | SAPO | LLDS | GSPO | DCPO | DAPO |", t.check_comparisons),
        (t.REPORT, "| **49** | 56 / 51 | 5231 команда |", "| **49** | 56 / 52 | 5231 команда |", t.check_results),
        (t.REPORT, "на 27 картах dev, добавил один финиш и потерял пять", "на 26 картах dev, добавил один финиш и потерял пять", t.check_unit_transfer),
        (t.REPORT, "на всех 100 картах, в двух изменились только по две поездки", "на всех 100 картах, в двух изменились только по три поездки", t.check_unit_transfer),
        (t.REPORT, "| 176 | 0,05 | 100 | 4 / 3 |", "| 176 | 0,05 | 100 | 4 / 2 |", t.check_cycle_grid),
        (t.REPORT, "в 93 парах", "в 94 парах", t.check_cycle_grid),
        (t.REPORT, "75% по всем 83 | 12 | 20 | 29 | 61 |", "75% по всем 83 | 13 | 19 | 29 | 61 |", t.check_double_transfer),
        (t.REPORT, "| Оба из 80 | Необязательно из 40 |", "| Оба из 60 | Необязательно из 40 |", t.check_double_transfer),
        (t.REPORT, "| 10 | 3 | 0 | 3 | 5 | 5 | 13 / 28 |", "| 10 | 3 | 0 | 3 | 4 | 6 | 13 / 28 |", t.check_prior_experience),
        (t.REPORT, "| 9 | 2 | 0 | 3 | 5 | 3 | 16 / 31 |", "| 9 | 2 | 0 | 3 | 5 | 3 | 17 / 31 |", t.check_prior_experience),
        (t.REPORT, "| 62 | 134 | 74 | 57 | 3 | 204 |", "| 62 | 134 | 75 | 56 | 3 | 204 |", t.check_short_timing),
        (t.REPORT, "только первый ход мог спасти 26 карт", "только первый ход мог спасти 34 карты", t.check_short_timing),
        (t.REPORT, "| 17–1146 | 5 / 4 / 0 |", "| 17–1146 | 4 / 5 / 0 |", t.check_dose_match),
        (t.REPORT, "| 34–496 | 2 / 7 / 1 |", "| 34–496 | 1 / 8 / 1 |", t.check_dose_match),
        (t.REPORT, "| 16 | 4 | 8 | 8 | 49 |", "| 16 | 4 | 7 | 8 | 49 |", t.check_fixed_repeat),
        (t.REPORT, "Всего в 47 из 48 замеров", "Всего в 46 из 48 замеров", t.check_fixed_repeat),
        (t.REPORT, "44, 42 и 44 финиша с 41 общей победой", "44, 42 и 44 финиша с 42 общей победой", t.check_movedose),
        (t.REPORT, "1001 из 3474 (28,8%)", "1002 из 3474 (28,8%)", t.check_rotated_starts),
        (t.REPORT, "72 из 405 |", "71 из 405 |", t.check_rotated_starts),
        (t.REPORT, "вариантов не превысил 14 из 160", "вариантов не превысил 15 из 160", t.check_tape_clean),
        (t.REPORT, "| 53 | 45 | 45 | 337 |", "| 54 | 44 | 45 | 337 |", t.check_trimmed_paths),
        (t.REPORT, "49 | 6 | `islands-006`", "49 | 7 | `islands-006`", t.check_start215),
        (t.REPORT, "`chambers-004`, `estuaries-010` | 2/8 | 22", "`chambers-004`, `estuaries-010` | 3/8 | 22", t.check_start215),
        (t.REPORT, "После 122 обновлений вернулась", "После 123 обновлений вернулась", t.check_start215),
        (t.REPORT, "216, Ближайшая проверенная | 31 | 29 | 26", "216, Ближайшая проверенная | 31 | 29 | 29", t.check_vote_report),
        (t.REPORT, "на 38-м ходу запад вместо востока", "на 39-м ходу запад вместо востока", t.check_vote_report),
        (t.REPORT, "217, `eachnativefull` | 389 | 7 | 8 | 10 | 394", "217, `eachnativefull` | 389 | 7 | 8 | 8 | 396", t.check_vote_report),
        (t.REPORT, "на train появилось 55 финишей и пропало 56", "на train появилось 56 финишей и пропало 55", t.check_vote_report),
        (t.REPORT, "| 32 | 49 | 48 | 47 |", "| 32 | 49 | 47 | 48 |", t.check_limits_and_rewards),
        (t.REPORT, "| 64 | 38 | 273 | 47 | 41 | 52 | 55 |", "| 64 | 38 | 273 | 47 | 41 | 52 | 54 |", t.check_limits_and_rewards),
        (t.REPORT, "Восток, цикл до лимита 4640 ходов", "Восток, цикл до лимита 464 ходов", t.check_target221),
        (t.REPORT, "изменились 120 из 128", "изменились 128 из 128", t.check_target221),
        (t.REPORT, "43/200, включая 17/160", "43/200, включая 19/160", t.check_target221),
        (t.REPORT, "с 0,48745 до 0,49738", "с 0,48745 до 0,49838", t.check_target221),
        (t.REPORT, "| 324 / 337 | 323 / 328 | 75 / 70 | 49 / 41 |", "| 324 / 337 | 324 / 328 | 75 / 70 | 49 / 41 |", t.check_column220),
        (t.REPORT, "| 322 / 328 | 75 / 73 | 49 / 43 |", "| 322 / 328 | 73 / 75 | 49 / 43 |", t.check_column220),
        (t.REPORT, "#точка-продолжения", "#заголовок-отсутствует", t.check_links),
        (t.FOLLOWUP/'README.md', 'Ветвей ', 'Ветвей 1', t.check_expenses),
        (t.PLAN, '| [160](', '| [000](', t.check_queue),
        (t.REPORT, '](../../results/E-0103/phase-roster.json)', '](missing-asset-local.md)', t.check_links)
    ]
    for verify in dict.fromkeys(case[-1] for case in cases):
        verify()
    for path, before, after, verify in cases:
        t.require(before in original(path), f"Обновите пример для {verify.__name__} — {before}")

        def edited(file):
            return original(file).replace(before, after, 1) if file == path else original(file)

        with patch.object(t, "text", edited):
            try:
                verify()
            except ValueError:
                continue
            raise RuntimeError(f"Проверка пропустила замену «{before}» на «{after}»")
    print("Обнаружены все контрольные искажения —", len(cases))


if __name__ == "__main__":
    main()
