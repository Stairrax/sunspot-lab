# Результаты наблюдений февраля и марта 2023 года

Таблицы диагностических расчётов 4–5 декабря 2026 года. Перенесены численные значения из сохранённых CSV; форматирование и представление чисел могут отличаться от оригинальных файлов. Проверены количество строк и столбцов, удалён служебный индекс представления таблиц. Это не побайтовые копии исходных CSV. FITS, архивы и временные рабочие данные не входят в Git.

| Файл | Строк данных | Столбцов |
|---|---:|---:|
| [feb_mar_frame_inventory.csv](feb_mar_frame_inventory.csv) | 26 | 6 |
| [feb_mar_initial_selection.csv](feb_mar_initial_selection.csv) | 36 | 10 |
| [feb_mar_provisional_tracks.csv](feb_mar_provisional_tracks.csv) | 66 | 15 |
| [feb_mar_threshold_audit.csv](feb_mar_threshold_audit.csv) | 175 | 11 |
| [feb_mar_dense_threshold.csv](feb_mar_dense_threshold.csv) | 330 | 7 |
| [feb_mar_fits_verified.csv](feb_mar_fits_verified.csv) | 26 | 16 |
| [feb_mar_boundary_check.csv](feb_mar_boundary_check.csv) | 66 | 3 |
| [feb_mar_spherical_coordinates.csv](feb_mar_spherical_coordinates.csv) | 49 | 10 |
| [feb_mar_spherical_summary.csv](feb_mar_spherical_summary.csv) | 38 | 19 |
| [mar5_morphology_diagnostic.csv](mar5_morphology_diagnostic.csv) | 13 | 19 |
| [mar5_template_diagnostic.csv](mar5_template_diagnostic.csv) | 52 | 10 |
| [mar_neighbor_matches.csv](mar_neighbor_matches.csv) | 273 | 13 |
| [mar_neighbor_summary.csv](mar_neighbor_summary.csv) | 6 | 7 |
| [mar_neighbor_residuals.csv](mar_neighbor_residuals.csv) | 76 | 6 |
| [mar_geometry_sensitivity.csv](mar_geometry_sensitivity.csv) | 8 | 12 |
| [mar_geometry_holdout.csv](mar_geometry_holdout.csv) | 7 | 9 |
| [mar_initial_seeds.csv](mar_initial_seeds.csv) | 7 | 3 |

Начальные координаты маркеров взяты из первого мартовского candidates.csv, только семь измеренных центров darkness. Идентификаторы кандидатов локальны для кадров. Пустые ячейки — отсутствующие измерения, не нули. feb_mar_initial_selection.csv отражает первоначальный журнал, а не окончательный статус выборки. Протоколы и ограничения: [обзор](../FEB_MAR_DENSE_REVIEW.md), [координаты](../FEB_MAR_SPHERICAL.md), [№5](../MAR5_DIAGNOSTIC.md), [соседние структуры](../MAR_NEIGHBOR_CONTROL.md), [геометрия](../MAR_GEOMETRY_CONTROL.md).

Результаты остаются предварительными; полная физическая погрешность и независимость активных областей не установлены.

## Дополнительные таблицы повторного расчёта

| Файл | Строк данных | Столбцов |
|---|---:|---:|
| [feb_mar_rejections.csv](feb_mar_rejections.csv) | 33 | 4 |
| [mar5_models.csv](mar5_models.csv) | 3 | 3 |
| [mar_neighbor_paired.csv](mar_neighbor_paired.csv) | 4 | 5 |
| [mar_neighbor_translation.csv](mar_neighbor_translation.csv) | 2 | 5 |

Отказы относятся к пяти порогам на 66 фиксированных вырезках, а не к полному отбору солнечного диска. Таблицы дополнительно сформированы при повторном расчёте 5 декабря.

## Повторный запуск

Из корня проекта в Windows CMD, существующее окружение Python 3.12:

```bat
.venv312\Scripts\python.exe -m pip install --only-binary=:all: -r requirements_hmi.txt
.venv312\Scripts\python.exe -m unittest test_feb_mar_diagnostics -v
.venv312\Scripts\python.exe run_mar_geometry_control.py
.venv312\Scripts\python.exe run_feb_mar_replay.py
.venv312\Scripts\python.exe run_mar_neighbor_control.py
```

Для диагностики №5 нужны оригинальные обзорные ZIP (имена путей подставить фактические):

```bat
.venv312\Scripts\python.exe run_mar5_diagnostic.py "C:\path\feb_mar_screen_review(1).zip" "C:\path\feb_mar_dense_review.zip"
```

- [run_feb_mar_replay.py](../../run_feb_mar_replay.py) — 26 FITS, радиальная нормировка, маски, два метода центра, регрессии, HAC с пропущенными отсчётами, LOO и отказы. Фиксированные окна 66 фрагментов; это не автоматический отбор всего диска.
- [run_mar5_diagnostic.py](../../run_mar5_diagnostic.py) — 13 фиксированных вырезок, 52 локальных совпадения, полиномиальная диагностика. SHA-256 обоих ZIP проверяется.
- [run_mar_neighbor_control.py](../../run_mar_neighbor_control.py) — 13 FITS, семь начальных центров, 273 сопоставления, сравнение остатков и трансляции.
- [run_mar_geometry_control.py](../../run_mar_geometry_control.py) — повторный расчёт по таблицам, FITS не нужны. Для использования результатов нового сопровождения предусмотрен параметр --matches.

Скрипты с FITS ищут нужные файлы по SHA-256 в hmi_data (или в --data). Ничего не скачивают. Результаты записываются в новые папки results_*; существующую папку не перезаписывают. Для повторного запуска указать другое имя через --output. Общие вычисления — [feb_mar_diagnostics.py](../../feb_mar_diagnostics.py). Пять регрессионных тестов — [test_feb_mar_diagnostics.py](../../test_feb_mar_diagnostics.py).

## Фактическая проверка 5 декабря 2026 года

Повторный расчёт выполнен в среде numpy 2.3.5, scipy 1.17.0, pandas 2.2.3, scikit-image 0.26.0. В проекте закреплена другая версия scikit-image (0.25.2); её совместимость с новыми запусками ещё нужно проверить. В тестовой среде отсутствовали Astropy и SunPy. Для двух скриптов с FITS использовалась подстановка существующего проверенного CFITSIO-чтения и парсинга заголовков в аргумент reader; все вычислительные функции совпадают с опубликованными. Штатный CLI с Astropy в этой среде не запускался.

| Проверка | Результат |
|---|---|
| 26 FITS, хеши, качество и метаданные | Все совпали |
| 49 координат основных треков | Максимум численного расхождения по таблице 1,16e-10 |
| 38 строк сводки | Максимум по числовым полям 1,71e-8, все временные статусы совпали |
| 66 масок, радиальная граница | Максимум расхождения радиальной доли 8,4e-17 |
| 13 строк морфологии №5 | Максимум по числовым полям 1,64e-12 |
| 52 локальных совпадения №5 | Максимум по числовым полям 1,13e-12 |
| 273 сопоставления соседних структур | Максимум по числовым полям 6,28e-9, все статусы совпали |
| 8 чувствительностей и 7 моделей переноса | Максимум по числовым полям 3,56e-15 |
| Пять новых тестов | 5/5 на первоначальных сохранённых CSV |

Для строк с разными физическими единицами максимум приведён как техническая проверка совпадения чисел, не как физическая ошибка. CSV в Git экспортированы из сохранённых таблиц; числа сверены по структуре, но побайтовые копии не утверждаются. Полный набор прежних тестов и новый CLI на Windows ещё не запускались. Не подменять проверку SunPy или независимую физическую калибровку проверкой воспроизводимости.
