"""Create Figure 1 from measured spectra and frozen input-range results."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from frequency_eis.data import build_measured_dataset


def plot_spectra(ax, frequency, values, stages, colors, title, units, zoom=False):
    low = frequency <= 1000
    inset = ax.inset_axes([.27, .19, .44, .44]) if zoom else None
    for stage, color in enumerate(colors, start=1):
        repeats = values[stages == stage]
        mean = repeats.mean(axis=0)
        sd = repeats.std(axis=0, ddof=1)
        ax.plot(frequency, mean, color=color, label=f"Stage {stage}")
        ax.fill_between(frequency, mean - sd, mean + sd, color=color, alpha=.12)
        if inset is not None:
            inset.plot(frequency[low], mean[low], color=color, linewidth=1)
            inset.fill_between(frequency[low], (mean - sd)[low], (mean + sd)[low],
                               color=color, alpha=.12)

    ax.set(xscale="log", xlim=(20, 1e6), ylabel=units)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(alpha=.18)
    if inset is not None:
        inset.set(xscale="log", xlim=(20, 1000), xticks=[20, 100, 1000],
                  xticklabels=["20", "100", "1k"])
        inset.tick_params(labelsize=7)
        inset.tick_params(axis="x", which="minor", labelbottom=False)
        inset.set_title("20–1,000 Hz detail", fontsize=8, pad=3)
        inset.grid(alpha=.18)


def plot_comparison(ax, evidence):
    designs = evidence.input_design.drop_duplicates().tolist()
    representations = evidence.representation.drop_duplicates().tolist()
    x = np.arange(len(designs))
    width = .36
    for index, representation in enumerate(representations):
        values = (evidence.loc[evidence.representation == representation]
                  .set_index("input_design").loc[designs, "coefficient_of_determination"])
        bars = ax.bar(x + (index - .5) * width, values, width, label=representation)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xticks(x, ["201-point\ncomplete spectrum", "98-point\ncomplete-range grid",
                      "98-point\nlow-frequency range"])
    ax.set(ylabel="Coefficient of determination", ylim=(0, 1))
    ax.set_title("E  Representation-dependent input-range effect", loc="left", fontweight="bold")
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.25)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--specimen", default="M10_01")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/figure_1_frequency_information.png")
    args = parser.parse_args()
    data, _ = build_measured_dataset(ROOT / "data/raw")
    rows = data.metadata.specimen_id.eq(args.specimen).to_numpy()
    stages = data.metadata.loc[rows, "concentration_stage"].to_numpy()
    if set(stages) != set(range(1, 7)):
        parser.error(f"{args.specimen} must have measurements for all six stages")
    magnitude = data.magnitude_ohm[rows]
    phase = data.phase_deg[rows]
    impedance = magnitude * np.exp(1j * np.deg2rad(phase))
    admittance_ms = 1000 / impedance
    evidence = pd.read_csv(ROOT / "results/reference/frequency_input_design.csv")

    fig = plt.figure(figsize=(11, 10), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, .92])
    fig.suptitle(f"Full-spectrum measured response: {args.specimen}", fontweight="bold")
    colors = plt.cm.viridis(np.linspace(.08, .92, 6))
    panels = [
        (magnitude / 1000, "A  Impedance magnitude", "|Z| (kΩ)", False),
        (phase, "B  Impedance phase", "φ (°)", True),
        (admittance_ms.real, "C  Conductance", "G (mS)", False),
        (admittance_ms.imag, "D  Susceptance", "B (mS)", True),
    ]
    for index, (values, title, units, zoom) in enumerate(panels):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        plot_spectra(ax, data.frequency_hz, values, stages, colors, title, units, zoom)
        if index == 0:
            ax.legend(ncol=2, fontsize=8, loc="center left", bbox_to_anchor=(.02, .68))
        if index >= 2:
            ax.set_xlabel("Frequency (Hz)")
    plot_comparison(fig.add_subplot(grid[2, :]), evidence)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()

