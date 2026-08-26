"""generate_report.py — Assemble a reproducible Markdown (and optional PDF) report.

Reads metrics and figures produced by earlier pipeline phases and compiles
a human-readable ``outputs/report.md`` summarising reconstruction, detection,
and ablation experiments.

Expected inputs (all auto-detected if the default output layout is used):

* ``outputs/results_summary.json`` — main evaluation metrics (from eval.py)
* ``outputs/ablation/ablation_summary.csv`` — ablation grid results
* ``outputs/figs/`` — evaluation figures
* ``outputs/ablation/plots/`` — ablation summary plots

Quick run::

    python code/generate_report.py
    python code/generate_report.py --pdf
    python code/generate_report.py \\
        --results outputs/results_summary.json \\
        --ablation outputs/ablation/ablation_summary.csv \\
        --fig-dir outputs/figs \\
        --out outputs/report.md --pdf
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path bootstrap (same pattern as ablation.py)
# ---------------------------------------------------------------------------
_project_root = str(Path(__file__).resolve().parent.parent)
_script_dir = str(Path(__file__).resolve().parent)
while _script_dir in sys.path:
    sys.path.remove(_script_dir)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
if "code" in sys.modules:
    del sys.modules["code"]


# ===================================================================== #
#  Helpers                                                               #
# ===================================================================== #

def load_results(path: Path) -> Optional[Dict[str, Any]]:
    """Load the main results summary from JSON or CSV.

    Returns a dict with top-level keys like ``recon``, ``indirect_detection``,
    ``direct_detection`` — or ``None`` if the file is missing / unparseable.
    """
    if not path.exists():
        return None

    if path.suffix == ".json":
        with open(path, "r") as f:
            return json.load(f)

    if path.suffix == ".csv":
        try:
            df = pd.read_csv(path)
            # Attempt to reconstruct the nested dict from a flat CSV
            return df.to_dict(orient="records")[0] if len(df) > 0 else None
        except Exception:
            return None

    return None


def load_ablation(path: Path) -> Optional[pd.DataFrame]:
    """Load the ablation summary CSV into a DataFrame.

    Returns ``None`` if *path* does not exist.
    """
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        # Ensure numeric columns
        for c in df.columns:
            if c not in ("sensor_count",):
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df["sensor_count"] = df["sensor_count"].astype(int)
        return df
    except Exception:
        return None


def embed_figure(
    fig_path: Path,
    caption: str,
    out_md_dir: Path,
) -> str:
    """Return a Markdown image embed if *fig_path* exists, else a note."""
    if fig_path.exists():
        rel = os.path.relpath(fig_path, out_md_dir).replace("\\", "/")
        return f"![{caption}]({rel})\n\n*{caption}*\n"
    return f"*(Figure not found: `{fig_path.name}`)*\n"


def _fmt(v: Any, decimals: int = 3) -> str:
    """Format a numeric value for the report table."""
    if v is None:
        return "—"
    try:
        fv = float(v)
        if math.isnan(fv) or math.isinf(fv):
            return "—"
        return f"{fv:.{decimals}f}"
    except (TypeError, ValueError):
        return str(v)


def _git_sha() -> Optional[str]:
    """Return short git SHA if inside a repo, else ``None``."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            cwd=_project_root,
        )
        return out.decode().strip()
    except Exception:
        return None


# ===================================================================== #
#  Ablation summary helpers                                              #
# ===================================================================== #

def compute_ablation_summary(df: pd.DataFrame) -> pd.DataFrame:
    """For each sensor_count compute best-SSIM and worst-indirect-RMS rows.

    Returns a tidy DataFrame with columns:
        sensor_count, best_SSIM, best_SSIM_noise, worst_RMS_mm, worst_RMS_noise
    """
    rows: List[Dict[str, Any]] = []
    for sc, grp in df.groupby("sensor_count"):
        best_ssim_row = grp.loc[grp["mean_SSIM"].idxmax()]
        worst_rms_row = grp.loc[grp["indirect_RMS_mm"].idxmax()]
        rows.append({
            "sensor_count": int(sc),
            "best_SSIM": float(best_ssim_row["mean_SSIM"]),
            "best_SSIM_noise": float(best_ssim_row["noise_level"]),
            "worst_indirect_RMS_mm": float(worst_rms_row["indirect_RMS_mm"]),
            "worst_RMS_noise": float(worst_rms_row["noise_level"]),
        })
    return pd.DataFrame(rows)


# ===================================================================== #
#  Markdown rendering                                                    #
# ===================================================================== #

def render_markdown(
    results: Optional[Dict[str, Any]],
    ablation_df: Optional[pd.DataFrame],
    fig_dirs: List[Path],
    out_path: Path,
    title: str,
    author: Optional[str],
    date_str: str,
) -> str:
    """Compose the full Markdown report string and write to *out_path*.

    Returns the Markdown text.
    """
    out_md_dir = out_path.parent
    sections: List[str] = []

    # ---- Title / metadata -------------------------------------------------
    header_lines = [f"# {title}\n"]
    meta = []
    if author:
        meta.append(f"**Author:** {author}")
    meta.append(f"**Date:** {date_str}")
    sha = _git_sha()
    if sha:
        meta.append(f"**Git SHA:** `{sha}`")
    if meta:
        header_lines.append("  \n".join(meta) + "\n")
    header_lines.append(
        "> Auto-generated report summarising the scramjet-isolator "
        "flow-field reconstruction and shock-train leading-edge detection "
        "experiments.\n"
    )
    sections.append("\n".join(header_lines))

    # ---- Methods ----------------------------------------------------------
    methods = [
        "## Methods\n",
        "The pipeline follows four stages:\n",
        "1. **Pressure interpolation** — Three wall-pressure sensors are "
        "temporally aligned with high-speed Schlieren image frames via cubic "
        "interpolation (`dataset_interpolate.py`).  An optional up-sampling "
        "step expands the 3 sensors to 20 virtual sensors (`to20` mode).",
        "2. **Image reconstruction** — A convolutional encoder–decoder "
        "(`ReconSmall`) maps the pressure vector to a single-channel "
        "Schlieren-like image (35 × 300 px).",
        "3. **Indirect detection** — An OpenCV-based gradient detector "
        "(`detect_improved.py`) locates the shock-train leading edge in the "
        "reconstructed image.",
        "4. **Direct regression** — A `DirectCNN` shares the encoder with "
        "`ReconSmall` and directly predicts the leading-edge pixel coordinate.\n",
    ]
    if results and "recon" in results:
        n = results["recon"].get("n_samples", "?")
        methods.append(f"Evaluation was performed on **{n}** test frames.\n")
    sections.append("\n".join(methods))

    # ---- Key metrics table ------------------------------------------------
    if results:
        table_lines = ["## Key Metrics\n"]
        rows_data: List[Dict[str, str]] = []

        recon = results.get("recon", {})
        if recon:
            rows_data.append({
                "Metric": "Avg SSIM",
                "Value": _fmt(recon.get("avg_SSIM")),
            })
            rows_data.append({
                "Metric": "Avg PSNR (dB)",
                "Value": _fmt(recon.get("avg_PSNR_dB"), 2),
            })
            rows_data.append({
                "Metric": "Avg Pearson CORR",
                "Value": _fmt(recon.get("avg_CORR")),
            })

        ind = results.get("indirect_detection", {})
        if ind:
            rows_data.append({
                "Metric": "Indirect RMS (mm)",
                "Value": _fmt(ind.get("RMS_mm")),
            })
            rows_data.append({
                "Metric": "Indirect MAE (px)",
                "Value": _fmt(ind.get("MAE_px")),
            })

        direct = results.get("direct_detection", {})
        if direct:
            rows_data.append({
                "Metric": "Direct RMS (mm)",
                "Value": _fmt(direct.get("RMS_mm")),
            })
            rows_data.append({
                "Metric": "Direct MAE (px)",
                "Value": _fmt(direct.get("MAE_px")),
            })

        if rows_data:
            tdf = pd.DataFrame(rows_data)
            table_lines.append(tdf.to_markdown(index=False))
            table_lines.append("")
        sections.append("\n".join(table_lines))
    else:
        sections.append("## Key Metrics\n\n*No results file found — skipped.*\n")

    # ---- Ablation summary -------------------------------------------------
    if ablation_df is not None and not ablation_df.empty:
        abl_lines = ["## Ablation Study\n"]
        abl_lines.append(
            "The table below shows **full ablation grid** results "
            "(sensor_count × noise σ):\n"
        )
        # Show the full grid in a compact table
        display_cols = [
            "sensor_count", "noise_level",
            "mean_SSIM", "mean_PSNR", "mean_CORR",
            "indirect_RMS_mm",
        ]
        if "direct_RMS_mm" in ablation_df.columns:
            display_cols.append("direct_RMS_mm")
        available_cols = [c for c in display_cols if c in ablation_df.columns]
        grid_df = ablation_df[available_cols].copy()
        for c in grid_df.columns:
            if grid_df[c].dtype in (float, np.float64):
                grid_df[c] = grid_df[c].apply(lambda v: _fmt(v, 3))
        abl_lines.append(grid_df.to_markdown(index=False))
        abl_lines.append("")

        # Best / worst summary
        summary_df = compute_ablation_summary(ablation_df)
        abl_lines.append("### Best / Worst per Sensor Count\n")
        abl_lines.append(summary_df.to_markdown(index=False))
        abl_lines.append("")

        # Save ablation_report.csv alongside report
        summary_csv = out_md_dir / "ablation_report.csv"
        summary_df.to_csv(summary_csv, index=False)
        abl_lines.append(f"*(Aggregated ablation stats saved to `{summary_csv.name}`)*\n")

        # Embed ablation plots
        for fig_dir in fig_dirs:
            for fname, cap in [
                ("metric_vs_noise.png", "Reconstruction & detection metrics vs noise level"),
                ("metric_vs_sensors.png", "Reconstruction & detection metrics vs sensor count"),
            ]:
                fp = fig_dir / fname
                if fp.exists():
                    abl_lines.append(embed_figure(fp, cap, out_md_dir))

        sections.append("\n".join(abl_lines))
    else:
        sections.append(
            "## Ablation Study\n\n*Ablation CSV not found — skipped. "
            "Run `code/ablation.py` first.*\n"
        )

    # ---- Figures section --------------------------------------------------
    fig_section = ["## Figures\n"]
    main_figures = [
        ("recon_vs_gt.png", "Reconstructed images vs ground-truth frames"),
        ("error_heatmap.png", "Pixel-wise reconstruction error heatmap"),
        ("pixel_scatter_indirect.png", "Indirect detection scatter (predicted vs GT pixel)"),
        ("pixel_scatter_direct.png", "Direct detection scatter (predicted vs GT pixel)"),
        ("edge_comparison.png", "Leading-edge position: GT vs indirect vs direct"),
        ("error_histogram_indirect.png", "Error histogram — indirect detection"),
        ("error_histogram_direct.png", "Error histogram — direct detection"),
    ]
    found_any = False
    for fname, cap in main_figures:
        for fig_dir in fig_dirs:
            fp = fig_dir / fname
            if fp.exists():
                fig_section.append(embed_figure(fp, cap, out_md_dir))
                found_any = True
                break  # only embed once per figure name
    if not found_any:
        fig_section.append("*No evaluation figures found.*\n")
    sections.append("\n".join(fig_section))

    # ---- Example results --------------------------------------------------
    examples_dir = Path(_project_root) / "outputs" / "examples"
    example_section = ["## Example Reconstructions\n"]
    if examples_dir.exists():
        cond_dirs = sorted([d for d in examples_dir.iterdir() if d.is_dir()])[:3]
        if cond_dirs:
            for cd in cond_dirs:
                recon_img = cd / "recon_examples.png"
                if recon_img.exists():
                    tag = cd.name
                    example_section.append(
                        embed_figure(recon_img, f"Condition: {tag}", out_md_dir)
                    )
        else:
            example_section.append("*No example sub-directories found.*\n")
    else:
        example_section.append("*`outputs/examples/` directory not found.*\n")
    sections.append("\n".join(example_section))

    # ---- Conclusions ------------------------------------------------------
    conclusions = [
        "## Conclusions & Recommended Next Steps\n",
        "- The ReconSmall encoder–decoder produces plausible Schlieren-like "
        "images from sparse pressure measurements; quantitative metrics "
        "(SSIM, PSNR) are reported above.",
        "- Indirect detection via gradient analysis provides a baseline; "
        "DirectCNN improves localisation precision when labels are available.",
        "- **Next steps:**",
        "  - Increase dataset size (more runs / data augmentation).",
        "  - Explore deeper architectures (U-Net, attention modules).",
        "  - Investigate temporal models (LSTM / Transformer) to leverage "
        "frame-to-frame continuity.",
        "  - Validate on held-out operating conditions (different Mach numbers).",
        "  - Perform uncertainty quantification (MC-dropout, ensembles).\n",
    ]
    sections.append("\n".join(conclusions))

    # ---- Appendix ---------------------------------------------------------
    appendix = ["## Appendix\n"]
    appendix.append("### Reproduction Commands\n")
    appendix.append("```bash")
    appendix.append("# 1. Train reconstruction model")
    appendix.append("python -m code.train_reconstruct --mode to20 --epochs 200")
    appendix.append("")
    appendix.append("# 2. Train direct regression model")
    appendix.append(
        "python -m code.train_direct --mode to20 --recon-weights outputs/models/recon_best.pt --epochs 100"
    )
    appendix.append("")
    appendix.append("# 3. Evaluate")
    appendix.append(
        "python -m code.eval --recon-path outputs/models/recon_best.pt "
        "--direct-path outputs/models/direct_best.pt --mode to20"
    )
    appendix.append("")
    appendix.append("# 4. Ablation")
    appendix.append(
        "python -m code.ablation --recon-path outputs/models/recon_best.pt "
        "--mode to20 --sensor-sets 20,14,10 --noise-levels 0.0,0.005,0.01,0.02,0.05"
    )
    appendix.append("")
    appendix.append("# 5. Generate this report")
    appendix.append("python -m code.generate_report --pdf")
    appendix.append("```\n")

    if sha:
        appendix.append(f"**Git commit:** `{sha}`\n")
    appendix.append(f"**Report generated:** {date_str}\n")
    sections.append("\n".join(appendix))

    # ---- Write ------------------------------------------------------------
    md_text = "\n---\n\n".join(sections)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    return md_text


# ===================================================================== #
#  PDF export                                                            #
# ===================================================================== #

def maybe_build_pdf(md_path: Path, pdf_path: Path) -> bool:
    """Convert Markdown to PDF via pandoc if available.

    Returns ``True`` on success, ``False`` otherwise.
    """
    pandoc = shutil.which("pandoc")
    if pandoc is None:
        print(
            "WARNING: pandoc not found — PDF export skipped.\n"
            "  Install pandoc: https://pandoc.org/installing.html\n"
            "  Windows:  winget install --id JohnMacFarlane.Pandoc\n"
            "  Then re-run with --pdf."
        )
        return False

    cmd = [
        pandoc,
        str(md_path),
        "-o", str(pdf_path),
        "--pdf-engine=xelatex",
        "-V", "geometry:margin=2.5cm",
        "-V", f"title:",  # suppress duplicate title
        "--standalone",
    ]

    # Fallback: try without xelatex if it fails
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return True
    except subprocess.CalledProcessError:
        # Retry with default engine
        cmd_simple = [
            pandoc,
            str(md_path),
            "-o", str(pdf_path),
            "--standalone",
        ]
        try:
            subprocess.run(cmd_simple, check=True, capture_output=True, text=True)
            return True
        except subprocess.CalledProcessError as e:
            print(f"WARNING: pandoc failed — {e.stderr[:300] if e.stderr else 'unknown error'}")
            return False


# ===================================================================== #
#  CLI & main                                                            #
# ===================================================================== #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate a Markdown (and optional PDF) results report"
    )
    p.add_argument(
        "--results", default=None,
        help="Path to results summary (JSON or CSV). "
             "Default: outputs/results_summary.json",
    )
    p.add_argument(
        "--ablation", default=None,
        help="Path to ablation CSV. Default: outputs/ablation/ablation_summary.csv",
    )
    p.add_argument(
        "--fig-dir", nargs="*", default=None,
        help="Directories containing figures. "
             "Default: outputs/figs  outputs/ablation/plots",
    )
    p.add_argument(
        "--out", default="outputs/report.md",
        help="Output Markdown file path",
    )
    p.add_argument(
        "--pdf", action="store_true",
        help="Also generate PDF via pandoc",
    )
    p.add_argument(
        "--title", default="Flowfield Reconstruction — Results Report",
    )
    p.add_argument("--author", default=None)
    p.add_argument(
        "--date", default=None,
        help="Date string for the report (default: today)",
    )
    return p.parse_args()


def main(args: argparse.Namespace) -> int:  # noqa: C901
    """Entry-point: load data, render Markdown, optionally produce PDF."""

    root = Path(_project_root)
    date_str = args.date or datetime.date.today().isoformat()

    # ---- Resolve results path ---------------------------------------------
    if args.results:
        results_path = Path(args.results)
    else:
        # auto-detect
        for candidate in [
            root / "outputs" / "results_summary.json",
            root / "outputs" / "results_summary.csv",
        ]:
            if candidate.exists():
                results_path = candidate
                break
        else:
            results_path = root / "outputs" / "results_summary.json"

    results = load_results(results_path)
    if results is None:
        print(f"WARNING: Results file not found ({results_path}). "
              "Metrics section will be empty.")

    # ---- Resolve ablation path --------------------------------------------
    if args.ablation:
        ablation_path = Path(args.ablation)
    else:
        ablation_path = root / "outputs" / "ablation" / "ablation_summary.csv"

    ablation_df = load_ablation(ablation_path)
    if ablation_df is None:
        print(f"WARNING: Ablation CSV not found ({ablation_path}). "
              "Ablation section will be skipped.")

    # ---- Resolve figure directories --------------------------------------
    if args.fig_dir:
        fig_dirs = [Path(d) for d in args.fig_dir]
    else:
        fig_dirs = [
            root / "outputs" / "figs",
            root / "outputs" / "ablation" / "plots",
        ]

    # ---- Render Markdown --------------------------------------------------
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = root / out_path

    print(f"Generating report → {out_path}")
    md_text = render_markdown(
        results=results,
        ablation_df=ablation_df,
        fig_dirs=fig_dirs,
        out_path=out_path,
        title=args.title,
        author=args.author,
        date_str=date_str,
    )
    print(f"  Markdown written ({len(md_text)} chars)")

    # ---- Optional PDF -----------------------------------------------------
    if args.pdf:
        pdf_path = out_path.with_suffix(".pdf")
        print(f"Attempting PDF export → {pdf_path}")
        ok = maybe_build_pdf(out_path, pdf_path)
        if ok:
            print(f"  PDF saved: {pdf_path}")

    # ---- Done -------------------------------------------------------------
    print("\nReport generation complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(parse_args()))
