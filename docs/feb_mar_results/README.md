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
