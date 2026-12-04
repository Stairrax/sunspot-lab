# Диагностические таблицы бюджета неопределённости

[Методика, источники и ограничения](../UNCERTAINTY_BUDGET.md). Численные значения экспортированы из результатов расчёта 5 декабря 2026 года; побайтовая идентичность исходным CSV не утверждается. Не являются окончательной калибровкой HMI.

- [geometric_scenarios.csv](geometric_scenarios.csv): 4 строк.
- [limb.csv](limb.csv): 52 строк.
- [limb_effects.csv](limb_effects.csv): 8 строк.
- [mar2_correlations.csv](mar2_correlations.csv): 8 строк.
- [mar2_morphology.csv](mar2_morphology.csv): 13 строк.
- [mar2_pairs.csv](mar2_pairs.csv): 3 строк.
- [mar2_windows.csv](mar2_windows.csv): 7 строк.
- [periodic_control.csv](periodic_control.csv): 20 строк.
- [intensity_noise_scenarios.csv](intensity_noise_scenarios.csv): 4 строк.

- [psf_scenarios.csv](psf_scenarios.csv): 8 сценариев дополнительного размытия.
- [mar_orbital_telemetry.csv](mar_orbital_telemetry.csv): 13 заголовков FITS.
- [mar_orbital_control.csv](mar_orbital_control.csv): 8 моделей регрессии.

Код: [run_uncertainty_budget.py](../../run_uncertainty_budget.py), [run_mar_instrument_control.py](../../run_mar_instrument_control.py). Протокол новой проверки: [MAR_INSTRUMENT_CONTROL.md](../MAR_INSTRUMENT_CONTROL.md).
