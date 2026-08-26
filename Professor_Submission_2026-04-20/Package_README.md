# BTP Results Submission Package

This folder contains the professor-facing results package for the scramjet flow-field reconstruction and detection project.

## Contents

- `Results_Summary.md`: Comprehensive written summary of the experiments, comparisons, and conclusions.
- `all_images/`: All image files collected from the project, preserving their original folder structure.
- `result_metrics/`: CSV and JSON metric/summary files from the `outputs/` directory.
- `Email_Draft.txt`: Ready-to-send email draft for sharing the attached zip file.

## Main Result Highlights

- Reconstruction performance exceeded the original paper across SSIM, PSNR, and Pearson correlation.
- The model stayed robust even when reducing the sensor count from 20 to 3-4 sensors.
- Uniform sensor reduction performed better than clustered PCA-guided sensor placement for the CNN reconstruction setup.
- The included images contain reconstruction comparisons, PCA maps, sensor placement figures, ablation plots, and evaluation heatmaps.
