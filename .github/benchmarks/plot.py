"""Render the CPU benchmark charts from cpu.json."""
import json
from pathlib import Path
from statistics import median

import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

DIRECTORY = Path(__file__).resolve().parent
INK = "#453a62"
STEADY = "#5e5086"
FIRST = "#8f4e8b"
CHARTS = (
    ("Iris · MLP", "Iris", "iris"),
    ("MNIST · MLP", "MNIST MLP", "mnist-mlp"),
    ("MNIST · CNN", "MNIST CNN", "mnist-cnn"),
    ("MNIST · LSTM", "MNIST LSTM", "mnist-lstm"),
    ("MNIST · ViT", "MNIST ViT", "mnist-vit"),
)


def plot(title, slug, frameworks):
    iris = slug == "iris"
    scale, unit = (1000, "ms") if iris else (1, "s")
    fig, ax = plt.subplots(figsize=(6.4, 3.35))
    fig.subplots_adjust(left=.135, right=.97, bottom=.15, top=.86)
    fig.text(.135, .93, title, color=INK, fontsize=18, weight="bold")
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="y", color="#9a8baa", alpha=.35, linewidth=.8)
    names = ["Synapse", "Hasktorch", "Grenade"]
    totals = []
    for position, name in enumerate(names):
        runs = frameworks.get(name) or frameworks.get(name + "*")
        if not runs:
            continue
        if name + "*" in frameworks:
            names[position] += "*"
        total = scale * median(run["training_seconds"] for run in runs)
        steady = scale * median(
            run["training_seconds"] - run["first_step_seconds"] for run in runs
        )
        totals.append(total)
        ax.bar(position, steady, width=.5, color=STEADY, linewidth=0)
        ax.bar(position, total - steady, bottom=steady, width=.5, color=FIRST, linewidth=0)
    ax.set_ylim(0, 100 if iris else max(totals) * 1.14)
    ax.set_xlim(-.55, 2.55)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel(f"Training time ({unit})", color=INK, labelpad=9)
    ax.tick_params(axis="both", length=0, pad=8, labelcolor=INK)
    ax.spines[:].set_visible(False)
    labels = [*fig.texts, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]
    for label in labels:
        label.set_path_effects([effects.withStroke(linewidth=1, foreground="#fefefe")])
    fig.savefig(DIRECTORY / f"cpu-{slug}.png", dpi=240, transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    tasks = json.loads((DIRECTORY / "cpu.json").read_text())["tasks"]
    for task, title, slug in CHARTS:
        plot(title, slug, tasks[task])
