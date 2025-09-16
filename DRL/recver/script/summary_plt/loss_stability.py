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

    average_loss = np.round(np.mean(y_coords_percent), 4) # 提高精度以观察微小差异

    total_samples = len(y_coords_percent)
    zero_loss_samples = np.sum(np.array(y_coords_percent) == 0)
    zero_loss_ratio = np.round((zero_loss_samples / total_samples) * 100, 2) if total_samples > 0 else 0

    return average_loss, zero_loss_ratio

SUMMARY_DIR = '/home/zcj/package/WebRTC/yuqian/yec/rtc_trans/results/Summary'

def plot_average_loss_stability(lab_name, experiment_name, algorithms_config, bar_width, zh=False):
    plt.style.use('seaborn-v0_8-whitegrid')
    setup_matplotlib_chinese_support()
    fig, ax = plt.subplots(figsize=(13, 9))

    plot_metrics = []
    for algo_conf in algorithms_config:
        video_zero_ratios = []
        print(f"\n--- 正在处理平均数据: {lab_name} - {algo_conf['display_name']} ---")
        for video_name in VIDEO_NAMES:
            filepath = os.path.join(BASE_DIR, video_name, lab_name, algo_conf['id'], f"{experiment_name}.txt")
            y_data = load_and_process_packet_loss_data(filepath)
            if y_data:
                _, zero_ratio = calculate_loss_stability(y_data)
                video_zero_ratios.append(zero_ratio)

        if not video_zero_ratios:
            print(f"警告: {algo_conf['display_name']} 在 {lab_name} 场景下所有视频均无数据。")
            continue

        final_zero_ratio = np.mean(video_zero_ratios)
        
        print(f"{algo_conf['display_name']} (所有视频平均): 平均零丢包样本占比 = {final_zero_ratio:.2f}%")
        
        plot_metrics.append({
            'zero_ratio': final_zero_ratio,
            'label': algo_conf['display_name'],
            'hatch': algo_conf['hatch']
        })

    if not plot_metrics:
        print(f"场景 {lab_name} 没有可绘制的聚合数据。退出。")
        plt.close(fig)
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
    ax.set_yticks(np.arange(97, 100.5, 1))
    ax.set_xticks(bar_positions)
    ax.set_xticklabels([m['label'] for m in plot_metrics], fontsize=FONT_SIZE)
    ax.tick_params(axis='y', labelsize=FONT_SIZE)
    plt.tight_layout()

    os.makedirs(SUMMARY_DIR, exist_ok=True)
    base_filename = f"avg_loss_stability_{lab_name}"
    plt.savefig(os.path.join(SUMMARY_DIR, f'{base_filename}.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(SUMMARY_DIR, f'{base_filename}.pdf'), bbox_inches='tight')
    print(f"\n平均丢包稳定性图像已保存到目录: {SUMMARY_DIR}")
    plt.show()

if __name__ == '__main__':
    for lab in LAB_NAMES:
        plot_average_loss_stability(
            lab_name=lab,
            experiment_name=LOG_NAME,
            algorithms_config=ALGORITHMS_CONFIG,
            bar_width=BAR_WIDTH,
            zh=False
        )