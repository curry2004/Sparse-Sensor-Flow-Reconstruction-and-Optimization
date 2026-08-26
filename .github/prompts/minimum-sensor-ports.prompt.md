---
name: minimum-sensor-ports
description: Find the minimum number of pressure ports that keeps quality close to cropped ref v1 eval while reporting tradeoffs versus 14-port behavior.
argument-hint: baseline=crop_ref_v1_eval; SSIM>=95%; CORR>=98%; PSNR_drop<=1.0dB; sensor_range=6-14
agent: agent
---
You are selecting the minimum viable pressure-port count for this project while keeping reconstruction quality close to the cropped ref v1 evaluation reference and reporting tradeoffs versus 14-port behavior.

Treat invocation arguments as constraints. Parse any provided baseline, thresholds, or sensor-range limits. If a field is missing, use defaults below.

Defaults:
- Baseline condition: crop_ref_v1_eval from [outputs/crop_ref_v1_eval/results_summary.json](../../outputs/crop_ref_v1_eval/results_summary.json)
- Baseline metric keys from crop_ref_v1_eval:
   - SSIM -> recon.avg_SSIM
   - CORR -> recon.avg_CORR
   - PSNR -> recon.avg_PSNR_dB
   - MSE -> recon.avg_MSE
- Quality targets:
  - SSIM >= 95% of baseline
  - CORR >= 98% of baseline
  - PSNR drop <= 1.0 dB versus baseline
  - MSE <= 115% of baseline
- Sensor range to test: 6 to 14 (descending)
- Model checkpoint: outputs/extra_pca_addon_model_v2/models/recon_best_loss.pt
- Evaluation mode: to20

Primary workflow:
1. Read existing outputs first:
   - [outputs/crop_ref_v1_eval/results_summary.json](../../outputs/crop_ref_v1_eval/results_summary.json)
   - [outputs/crop_ref_v1_eval/dataset_info.json](../../outputs/crop_ref_v1_eval/dataset_info.json)
   - [outputs/extra_pca_sensor_study_final/summary.json](../../outputs/extra_pca_sensor_study_final/summary.json)
   - [outputs/extra_pca_sensor_study_final/selected_sensor_sets.json](../../outputs/extra_pca_sensor_study_final/selected_sensor_sets.json)
2. For each keep_sensors value k in the requested/default range, run:
   - python code/extra_pca_sensor_study.py --recon-path outputs/extra_pca_addon_model_v2/models/recon_best_loss.pt --mode to20 --keep-sensors k --out-dir outputs/sensor_min_search/keep_k
3. For each k, compare highk and lowk from that run and keep the better of the two according to:
   - higher SSIM
   - then higher CORR
   - then lower MSE
4. Compute relative change versus baseline for SSIM, CORR, PSNR, and MSE using crop_ref_v1_eval recon averages.
5. Select the minimum k that satisfies all thresholds.
6. If none satisfies thresholds, report the smallest gap-to-target candidate and recommend the closest feasible k.

Output format:
- Decision: one-line recommendation with minimum k and chosen set type (highk or lowk)
- Comparison table: k, chosen set, SSIM, CORR, PSNR, MSE, and percent/delta vs baseline
- Threshold check: pass/fail per metric for the selected k
- Evidence: file paths used and key commands run
- Next experiments: 2 to 4 concrete follow-ups (for example threshold sensitivity or seed robustness)

Constraints:
- Use [code/extra_pca_sensor_study.py](../../code/extra_pca_sensor_study.py) as the evaluator.
- Keep recommendations quantitative and tied to measured outputs.
- If required files are missing, state exactly what is missing and provide the next command to produce it.
