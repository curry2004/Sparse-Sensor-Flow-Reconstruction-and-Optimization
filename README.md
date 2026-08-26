# Flowfield Reconstruction Project

Minimal scaffold to reproduce the scramjet isolator paper pipeline: interpolate pressure -> reconstruct flow images -> detect shock-train leading edge -> fine-tune direct regression.

## Extra experiment (separate from paper reproduction)

This repository now includes a standalone PCA-guided sensor study that is intentionally outside the paper reproduction path.

It selects two 14-sensor sets from the 20 virtual sensors:
- High-energy set: sensors located near high PCA-energy image regions
- Low-energy set: sensors located near low PCA-energy image regions

Then it compares reconstruction quality for:
- full20 (all 20 sensors)
- high14
- low14

Run it with:

```bash
python code/extra_pca_sensor_study.py \
	--recon-path outputs/models/recon_best.pt \
	--mode to20 \
	--keep-sensors 14 \
	--out-dir outputs/extra_pca_sensor_study
```

Outputs are saved to `outputs/extra_pca_sensor_study` and do not modify paper-result folders.

## Quick start

```bash
# create venv and install
bash setup_venv.sh
# run a simple dataset sanity check
python -c "from code.dataset_interpolate import FlowPressureInterpolatedDataset; print('ok')"
```
