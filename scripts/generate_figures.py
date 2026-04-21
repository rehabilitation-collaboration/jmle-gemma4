"""Generate manuscript figures for JMLE-Gemma4 paper."""
import matplotlib.pyplot as plt
import numpy as np
import os

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Data from Table 1
years = ["112th", "113th", "114th", "115th", "116th", "117th", "118th", "119th"]
years_short = ["112", "113", "114", "115", "116", "117", "118", "119"]

# Mandatory scores (%)
raw_mand = [81.0, 76.0, 80.0, 77.0, 80.0, 88.0, 74.0, 79.0]
v3_mand = [86.0, 78.0, 79.0, 81.0, 81.0, 80.0, 73.0, 81.0]
sc3_mand = [85.0, 79.0, 84.0, 83.0, 81.0, 83.0, 74.0, 83.0]

# General scores (%)
raw_gen = [68.3, 71.7, 70.3, 74.3, 72.7, 72.2, 74.0, 76.3]
v3_gen = [66.0, 71.7, 67.0, 72.0, 73.7, 73.2, 73.7, 77.0]
sc3_gen = [66.7, 72.7, 70.7, 75.3, 74.0, 74.2, 75.0, 78.3]

# Pass/fail for SC3
sc3_pass = [False, False, True, True, True, True, False, True]

plt.rcParams.update({
    'font.size': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})


def figure1():
    """Progressive improvement across conditions - grouped bar chart."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    x = np.arange(len(years_short))
    width = 0.25

    # Mandatory questions
    bars1 = ax1.bar(x - width, raw_mand, width, label='Raw', color='#9ecae1', edgecolor='white')
    bars2 = ax1.bar(x, v3_mand, width, label='v3 Prompt', color='#4292c6', edgecolor='white')
    bars3 = ax1.bar(x + width, sc3_mand, width, label='SC3', color='#084594', edgecolor='white')
    ax1.axhline(y=80, color='red', linestyle='--', linewidth=1.5, label='Pass threshold (80%)')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Mandatory Questions')
    ax1.set_ylim(65, 95)
    ax1.legend(loc='lower right', fontsize=9)
    ax1.grid(axis='y', alpha=0.3)

    # General questions
    bars4 = ax2.bar(x - width, raw_gen, width, label='Raw', color='#a1d99b', edgecolor='white')
    bars5 = ax2.bar(x, v3_gen, width, label='v3 Prompt', color='#41ab5d', edgecolor='white')
    bars6 = ax2.bar(x + width, sc3_gen, width, label='SC3', color='#005a32', edgecolor='white')
    ax2.axhline(y=70, color='red', linestyle='--', linewidth=1.5, label='Pass threshold (70%)')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('General Questions')
    ax2.set_xlabel('Examination Year')
    ax2.set_ylim(58, 85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(years_short)
    ax2.legend(loc='lower right', fontsize=9)
    ax2.grid(axis='y', alpha=0.3)

    # Mark passing years with stars
    for i, passed in enumerate(sc3_pass):
        if passed:
            ax1.annotate('*', xy=(x[i] + width, sc3_mand[i] + 1),
                        ha='center', fontsize=14, color='gold', fontweight='bold')

    fig.suptitle('Figure 1. JMLE Accuracy Across Eight Examination Years', fontsize=12, y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "figure1_progressive_improvement.png"))
    plt.close()
    print("Figure 1 saved.")


def figure2():
    """SC3 improvement over v3 - scatter plot."""
    fig, ax = plt.subplots(figsize=(7, 6))

    # Calculate differences
    delta_mand = [sc3_mand[i] - v3_mand[i] for i in range(8)]
    delta_gen = [sc3_gen[i] - v3_gen[i] for i in range(8)]

    # Color by pass status under SC3
    colors = ['#2ca02c' if p else '#d62728' for p in sc3_pass]

    scatter = ax.scatter(delta_gen, delta_mand, c=colors, s=120, edgecolors='black', linewidth=0.8, zorder=5)

    # Label each point with year
    for i, year in enumerate(years_short):
        ax.annotate(year, (delta_gen[i], delta_mand[i]),
                   textcoords="offset points", xytext=(8, 5), fontsize=9)

    # Reference lines
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.8, alpha=0.5)
    ax.axvline(x=0, color='gray', linestyle='-', linewidth=0.8, alpha=0.5)

    # Quadrant labels
    ax.text(3.5, 4.5, 'Both improved', fontsize=9, color='green', alpha=0.7, ha='center')
    ax.text(-0.5, -0.8, 'Both decreased', fontsize=9, color='red', alpha=0.7, ha='center')

    ax.set_xlabel('General Question Score Change (SC3 - v3, pp)')
    ax.set_ylabel('Mandatory Question Score Change (SC3 - v3, pp)')
    ax.set_title('Figure 2. Effect of Self-Consistency (SC3) on Scores')

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2ca02c', edgecolor='black', label='SC3 Pass'),
        Patch(facecolor='#d62728', edgecolor='black', label='SC3 Fail'),
    ]
    ax.legend(handles=legend_elements, loc='lower right')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "figure2_sc3_improvement.png"))
    plt.close()
    print("Figure 2 saved.")


def figure3():
    """Quantization impact on 119th examination."""
    fig, ax = plt.subplots(figsize=(7, 5))

    categories = ['Mandatory', 'General']
    bf16_scores = [81.0, 77.0]
    q4_cuda_scores = [75.0, 72.7]
    q4_mps_scores = [81.5, 68.0]

    x = np.arange(len(categories))
    width = 0.22

    bars1 = ax.bar(x - width, bf16_scores, width, label='BF16 (CUDA)', color='#2171b5', edgecolor='white')
    bars2 = ax.bar(x, q4_cuda_scores, width, label='Q4_K_M (CUDA)', color='#6baed6', edgecolor='white')
    bars3 = ax.bar(x + width, q4_mps_scores, width, label='Q4_K_M (MPS)', color='#bdd7e7', edgecolor='white')

    # Pass thresholds
    ax.axhline(y=80, color='red', linestyle='--', linewidth=1.2, alpha=0.7)
    ax.axhline(y=70, color='orange', linestyle='--', linewidth=1.2, alpha=0.7)
    ax.text(1.55, 80.5, 'Mandatory threshold (80%)', fontsize=8, color='red', alpha=0.8)
    ax.text(1.55, 70.5, 'General threshold (70%)', fontsize=8, color='orange', alpha=0.8)

    # Annotations for the 6-point drop
    ax.annotate('', xy=(x[0], q4_cuda_scores[0]), xytext=(x[0] - width, bf16_scores[0]),
               arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
    ax.text(x[0] - 0.05, 78, '-6 pp', fontsize=9, color='red', fontweight='bold', ha='center')

    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Figure 3. Impact of Quantization on 119th JMLE Performance')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(60, 90)
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "figure3_quantization_impact.png"))
    plt.close()
    print("Figure 3 saved.")


if __name__ == "__main__":
    figure1()
    figure2()
    figure3()
    print(f"\nAll figures saved to: {OUTPUT_DIR}")
