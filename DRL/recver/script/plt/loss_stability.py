import numpy as np
import matplotlib.pyplot as plt
from pylab import mpl
import os

BASE_DIR = '/home/zcj/package/WebRTC/yuqian/yec/rtc_trans/results'
VIDEO_NAMES = ['BigBuckBunny/', 'CSGO/', 'RoastDuck/']
LAB_NAMES = ['5g', '4g']
LOG_NAME = 'packet loss'
FONT_NAME = 'Noto Sans CJK JP'
BAR_WIDTH = 0.3

ALGORITHMS_CONFIG = [
    {'id': 'webrtc', 'display_name': 'WR', 'hatch': '/'},
    {'id': 'pensieve', 'display_name': 'Pen', 'hatch': '-'},
    {'id': 'mamba', 'display_name': 'Mam', 'hatch': 'x'},
    {'id': 'hughes', 'display_name': 'HugN', 'hatch': '\\'},
    {'id': 'hughes_llm', 'display_name': 'Hug', 'hatch': '.'},
]

FONT_SIZE = 62

def setup_matplotlib_chinese_support(font_name=FONT_NAME):
    try:
        mpl.rcParams['font.sans-serif'] = [font_name]
    except Exception:
        print(f"警告：设置字体 '{font_name}' 失败。")
    mpl.rcParams['axes.unicode_minus'] = False

def load_and_process_packet_loss_data(filepath):
    if not os.path.exists(filepath): return None
    y_coords_percent = []
    with open(filepath, 'r') as f:
        for line in f:
            try:
                parts = line.split()
                loss_percent = float(parts[-1]) / 256 * 100
                y_coords_percent.append(loss_percent)
            except (IndexError, ValueError): continue
    return y_coords_percent if y_coords_percent else None

def calculate_loss_stability(y_coords_percent):
    if not y_coords_percent:
        return 0.0, 0.0

    average_loss = np.round(np.mean(y_coords_percent), 4)

    total_samples = len(y_coords_percent)
    zero_loss_samples = np.sum(np.array(y_coords_percent) == 0)
    zero_loss_ratio = np.round((zero_loss_samples / total_samples) * 100, 2) if total_samples > 0 else 0

    return average_loss, zero_loss_ratio

def plot_loss_stability(video_name, lab_name, experiment_name, algorithms_config, bar_width, zh=False):
    plt.style.use('seaborn-v0_8-whitegrid')
    setup_matplotlib_chinese_support()
    fig, ax = plt.subplots(figsize=(13, 9))

    plot_metrics = []
    for algo_conf in algorithms_config:
        filepath = os.path.join(BASE_DIR, video_name, lab_name, algo_conf['id'], f"{experiment_name}.txt")
        print(f"\n--- 正在处理: {lab_name} - {algo_conf['display_name']} ---")
        y_data = load_and_process_packet_loss_data(filepath)
        if y_data is None:
            continue
        
        avg_loss, zero_ratio = calculate_loss_stability(y_data)
        print(f"{algo_conf['display_name']}: 平均丢包率 = {avg_loss}%")
        print(f"{algo_conf['display_name']}: 零丢包样本占比 = {zero_ratio}%")
        
        plot_metrics.append({
            'zero_ratio': zero_ratio,
            'label': algo_conf['display_name'],
            'hatch': algo_conf['hatch']
        })

    if not plot_metrics:
        return

    num_bars = len(plot_metrics)
    colors = plt.colormaps['Set2'].colors
    bar_positions = np.arange(num_bars)
    ratios = np.array([m['zero_ratio'] for m in plot_metrics])

    bars = ax.bar(bar_positions, ratios, bar_width, color=colors[:num_bars], edgecolor='black')
    for bar, metric in zip(bars, plot_metrics):
        bar.set_hatch(metric['hatch'])
    ax.bar_label(bars, padding=3, fontsize=FONT_SIZE, fmt='%.1f')

    y_label = '零丢包样本占比 (%)' if zh else 'Zero-Loss Ratio (%)'
    ax.set_ylabel(y_label, fontsize=FONT_SIZE, y=0.45)

    ax.set_ylim(97, 100)
    y_ticks = np.arange(97, 100.5, 1)
    ax.set_yticks(y_ticks)

    ax.set_xticks(bar_positions)
    ax.set_xticklabels([m['label'] for m in plot_metrics], fontsize=FONT_SIZE)
    ax.tick_params(axis='y', labelsize=FONT_SIZE)


    plt.tight_layout()

    output_dir = os.path.join(BASE_DIR, video_name, lab_name)
    os.makedirs(output_dir, exist_ok=True)
    base_filename = "loss_stability_comparison"
    plt.savefig(os.path.join(output_dir, f'{base_filename}.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, f'{base_filename}.pdf'), bbox_inches='tight')
    plt.show()

if __name__ == '__main__':
    for video in VIDEO_NAMES:
        for lab in LAB_NAMES:
            plot_loss_stability(
                video_name = video,
                lab_name=lab,
                experiment_name=LOG_NAME,
                algorithms_config=ALGORITHMS_CONFIG,
                bar_width=BAR_WIDTH,
                zh=False
            )