"""Draw the MotiTrack pipeline figure used in the paper (paper/figures/pipeline.png)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

STAGES = [
    ("Microscope\nvideo", "50 FPS,\n640x480", "#6b7580"),
    ("Detection", "YOLOv8s\n960 px", "#124e5c"),
    ("Tracking", "ByteTrack,\npersistent ID", "#124e5c"),
    ("Drift\nremoval", "median\nframe shift", "#2a7f8e"),
    ("Kinematics", "VCL VSL VAP\nLIN STR WOB ALH", "#e0651b"),
    ("WHO class", "a / b / c / d\nrules", "#e0651b"),
    ("Report", "percentages,\nPDF, video", "#1c2230"),
]

fig, ax = plt.subplots(figsize=(10, 1.9))
ax.set_xlim(0, len(STAGES) * 1.45)
ax.set_ylim(0, 1)
ax.axis("off")
for i, (title, sub, color) in enumerate(STAGES):
    x = i * 1.45 + 0.05
    ax.add_patch(FancyBboxPatch((x, 0.12), 1.2, 0.76, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=color, ec="none"))
    ax.text(x + 0.6, 0.68, title, ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    ax.text(x + 0.6, 0.35, sub, ha="center", va="center", color="white", fontsize=7)
    if i < len(STAGES) - 1:
        ax.add_patch(FancyArrowPatch((x + 1.22, 0.5), (x + 1.43, 0.5), arrowstyle="-|>", mutation_scale=9, color="#444"))
fig.savefig(Path(__file__).parent / "figures" / "pipeline.png", dpi=200, bbox_inches="tight")
