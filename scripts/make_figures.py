import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Rectangle

root = Path(__file__).resolve().parents[1]
out = root / 'docs/figures'
out.mkdir(parents=True, exist_ok=True)
for path in Path('/usr/share/fonts/truetype/liberation').glob('LiberationSerif-*.ttf'):
    font_manager.fontManager.addfont(str(path))
plt.rcParams.update({
    'font.family': 'Liberation Serif', 'font.size': 11,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.7, 'savefig.dpi': 220,
    'pdf.fonttype': 42,
})
ink, gray, accent = '#222222', '#777777', '#783e38'

fig, ax = plt.subplots(figsize=(10.5, 3.25))
ax.set(xlim=(0, 12), ylim=(0, 4))
ax.axis('off')


def box(x, y, w, h, label, fill='white'):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill,
                           edgecolor=ink, linewidth=0.8))
    ax.text(x + w / 2, y + h / 2, label, ha='center', va='center', fontsize=11)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                mutation_scale=10, color=ink, lw=0.9))


ax.add_patch(Rectangle((2.3, .25), 6.6, 3.5, fill=False,
                       edgecolor=gray, linestyle=(0, (5, 3)), linewidth=0.8))
box(.15, 2.4, 1.85, .85, 'Activation /\nweight SRAM')
box(2.6, 2.4, 1.3, .85, 'L0\nskew')
box(4.5, 2.1, 2.1, 1.45, '8 × 8 array\n4-bit operands\n24-bit psums', '#f1f1f1')
box(7.2, 2.4, 1.4, .85, 'OFIFO\nalign')
box(9.5, 2.4, 2.1, .85, 'Psum SRAM\n+ stored Y0')
box(5.8, .65, 2.8, .95, 'SFU: sum / ReLU /\nshift-add / reconstruct')
for start, end in [(2, 2.6), (3.9, 4.5), (6.6, 7.2), (8.6, 9.5)]:
    arrow(start, 2.82, end, 2.82)
ax.plot([10, 10], [2.4, 1.42], color=ink, lw=.9)
arrow(10, 1.42, 8.6, 1.42)
ax.plot([8.6, 11.1], [.87, .87], color=ink, lw=.9)
arrow(11.1, .87, 11.1, 2.4)
ax.text(9.23, 1.58, 'read', fontsize=9, ha='center')
ax.text(10.03, .55, 'write back', fontsize=9, ha='center')
ax.text(2.6, .5, 'corelet (mapped)', fontsize=10)
ax.text(.3, 1.2, 'Testbench controller\nthrough core ports', fontsize=10)
fig.tight_layout(pad=.5)
for extension in ['png', 'pdf']:
    fig.savefig(out / f'architecture.{extension}', bbox_inches='tight')
plt.close(fig)

sim = json.loads((root / 'results/simulation.json').read_text())
video = sorted((row for row in sim if row['case'] == 'video'), key=lambda row: row['mode'])
fig, ax = plt.subplots(figsize=(6, 2.65))
bars = ax.barh(['Conventional', 'Differential'], [row['cycles'] for row in video],
               color=['#b5b5b5', '#555555'], edgecolor=ink, linewidth=.5, height=.45)
for bar, row in zip(bars, video):
    ax.text(bar.get_width() + 2500, bar.get_y() + bar.get_height() / 2,
            f"{row['cycles']:,}", va='center')
ax.set_xlim(0, 205000)
ax.set_xlabel('Controller cycles for four frames')
ax.invert_yaxis()
ax.set_xticks([0, 50000, 100000, 150000, 200000], ['0', '50,000', '100,000', '150,000', '200,000'])
ax.grid(axis='x', color='#dddddd', linewidth=.5)
ax.set_axisbelow(True)
fig.tight_layout()
for extension in ['png', 'pdf']:
    fig.savefig(out / f'video_cycles.{extension}', bbox_inches='tight')
plt.close(fig)

history_path = root / 'results/qat/history.json'
if history_path.exists():
    history = json.loads(history_path.read_text())
    model = json.loads((root / 'results/model/metrics.json').read_text())
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    for key, label, color, line in [('train_accuracy', 'Fine-tuning split', gray, '-'),
                                    ('val_accuracy', 'Fine-tuning holdout', ink, '--')]:
        ax.plot([row['epoch'] for row in history], [row[key] for row in history],
                label=label, color=color, linestyle=line, linewidth=1.1,
                marker='.', markersize=3)
    ax.plot(model['selected_epoch'], model['test_accuracy'], marker='x',
            color=accent, markersize=7, markeredgewidth=1.5, linestyle='none',
            label='Full test (selected checkpoint)')
    ax.annotate(f"{model['test_accuracy']:.2f}%", (model['selected_epoch'], model['test_accuracy']),
                xytext=(7, 0), textcoords='offset points', va='center', fontsize=10)
    ax.set(xlabel='Epoch', ylabel='Accuracy (%)', ylim=(87, 100.5))
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.26),
              ncol=3, fontsize=8.7, columnspacing=1, handlelength=1.8)
    ax.grid(color='#e2e2e2', linewidth=.5)
    fig.tight_layout()
    fig.savefig(out / 'training.png', bbox_inches='tight')
    plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.set(xlim=(0, 10), ylim=(0, 5))
ax.axis('off')
for row in range(2):
    for col in range(2):
        x, y = 1 + col * 2, 1 + (1 - row) * 1.5
        ax.add_patch(Rectangle((x, y), 1.8, 1.3,
                               facecolor='#ededed' if row == col else 'white',
                               edgecolor=ink, linewidth=.8))
        ax.text(x + .9, y + .65, f'W[{row},{col}]\n8 × 8', ha='center', va='center')
ax.text(1, 4.3, 'A 16 × 16 weight plane', fontsize=12)
ax.text(5.5, 3.1, 'Y0 = W00 X0 + W01 X1\nY1 = W10 X0 + W11 X1', linespacing=2)
ax.text(5.5, 1.2, 'Same 64 PEs\nAccumulate across input tiles\nReLU after the final tile', linespacing=1.6)
fig.tight_layout()
for extension in ['png', 'pdf']:
    fig.savefig(out / f'tiling.{extension}', bbox_inches='tight')
plt.close(fig)
