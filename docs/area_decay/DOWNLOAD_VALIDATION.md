# Download remaining Kislovodsk candidates

Run from the repository root in Windows CMD:

```bat
.venv312_new\Scripts\python.exe collect_kisl_validation.py --check-plan
.venv312_new\Scripts\python.exe -u collect_kisl_validation.py --source obsun
.venv312_new\Scripts\python.exe -u collect_kisl_validation.py --source hmi
```

The existing frozen candidate_split.csv is the only plan. 34 new candidates (22 calibration and 12 holdout), 21 distinct observation times, 21 dates. No development targets. The HMI loader is reused from the successful five-frame pilot: hmi.ic_720s, nearest QUALITY=0 record within 15 minutes, geometry metadata, FITS SHA-256, staged downloads. Valid cached frames are reused. Invalid caches are reported, not overwritten. Packages contain at most three frames, with a batch manifest even when a frame is unavailable. Send all results_kisl_validation/hmi/kisl_hmi_validation_part*.zip and results_kisl_validation/obsun/obsun_kisl_validation.zip. If partial, send the available packages and hmi_manifest.json (if present). ObsUn uses the previously successful page slot 09; additional slots can be requested with --slots. Coverage is a screening flag, not proof of identity, morphology, or independence. All failures and raw HTML are retained in the output. No segmentation or model fitting takes place. Single frames are for morphology and area agreement; continuous decay series will be selected separately.
