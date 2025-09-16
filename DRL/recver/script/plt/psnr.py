import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
from pylab import mpl
import os

BASE_DIR = '/home/zcj/package/WebRTC/yuqian/yec/rtc_trans/results'
VIDEO_NAMES = ['BigBuckBunny/', 'CSGO/', 'RoastDuck/']
LAB_NAMES = ['5g', '4g']
LOG_NAME = 'psnr'
CDF_LOW = 15
CDF_HIGH = 40
FONT_NAME = 'Noto Sans CJK JP'

ALGORITHMS_CONFIG = [
    {'id': 'webrtc', 'display_name': 'WebRTC', 'linestyle': '--',
     'filter_psnr_lower_bound': None, 'filter_psnr_upper_bound': None},
    {'id': 'pensieve', 'display_name': 'Pensieve', 'linestyle': '-.',
     'filter_psnr_lower_bound': None, 'filter_psnr_upper_bound': None},
    {'id': 'mamba', 'display_name': 'Mamba', 'linestyle': ':',
     'filter_psnr_lower_bound': None, 'filter_psnr_upper_bound': None},
    {'id': 'hughes', 'display_name': 'HughesNN', 'linestyle': '-',
     'filter_psnr_lower_bound': None, 'filter_psnr_upper_bound': None},
    {'id': 'hughes_llm', 'display_name': 'Hughes', 'linestyle': '-',
     'filter_psnr_lower_bound': None, 'filter_psnr_upper_bound': None},
]

FONT_SIZE = 62
LEGEND_SIZE = 42
LINE_WIDTH = 5

def setup_matplotlib_chinese_support(font_name=FONT_NAME):
    try:
        mpl.rcParams['font.sans-serif'] = [font_name]
    except Exception:
        print(f"警告：设置字体 '{font_name}' 失败。")
    mpl.rcParams['axes.unicode_minus'] = False

def load_and_process_psnr_data(filepath, psnr_filter_lower_bound=None, psnr_filter_upper_bound=None):
    if not os.path.exists(filepath): return None
    psnr_values = []
    with open(filepath, 'r') as f:
        for line in f:
            try:
                if line.startswith('index='):
                    temp_psnr_str = line.split('psnr=')[-1].split('dB')[0]
                    psnr_val = float(temp_psnr_str)
                    if psnr_filter_lower_bound is not None and psnr_val < psnr_filter_lower_bound: continue
                    if psnr_filter_upper_bound is not None and psnr_val >= psnr_filter_upper_bound: continue
                    psnr_values.append(psnr_val)
            except (IndexError, ValueError): continue
    return psnr_values if psnr_values else None

def calculate_psnr_statistics(psnr_values):
    if not psnr_values: return 0.0
    return np.round(np.mean(psnr_values), 2)

def plot_psnr_cdf(video_name, lab_name, experiment_name, algorithms_config, cdf_low, cdf_high, zh=False):
    plt.style.use('seaborn-v0_8-whitegrid')
    setup_matplotlib_chinese_support()
    fig, ax = plt.subplots(figsize=(13, 9))
    plotted_data_exists = False
    num_lines = len(algorithms_config)
    colors = plt.colormaps['Set2'].colors

    for i, algo_conf in enumerate(algorithms_config):
        filepath = os.path.join(BASE_DIR, video_name, lab_name, algo_conf['id'], f"{experiment_name}.txt")
        print(f"\n--- 正在处理: {lab_name} - {algo_conf['display_name']} ---")
        psnr_data = load_and_process_psnr_data(filepath,
                                               psnr_filter_lower_bound=algo_conf['filter_psnr_lower_bound'],
                                               psnr_filter_upper_bound=algo_conf['filter_psnr_upper_bound'])
        if psnr_data is None:
            continue
        
        avg_psnr = calculate_psnr_statistics(psnr_data)
        print(f"{algo_conf['display_name']} 平均 PSNR = {avg_psnr} dB")

        ecdf = sm.distributions.ECDF(psnr_data)
        cdf_x = np.linspace(cdf_low, cdf_high, 500)
        cdf_y = ecdf(cdf_x)
        
        ax.plot(cdf_x, cdf_y, linestyle=algo_conf['linestyle'], linewidth=LINE_WIDTH, color=colors[i], label=algo_conf['display_name'])
        plotted_data_exists = True

    if not plotted_data_exists:
        return

    ax.tick_params(labelsize=FONT_SIZE)
    x_label = 'PSNR (dB)'
    y_label = 'CDF'
    legend_title = ""
    ax.set_xlabel(x_label, fontsize=FONT_SIZE)
    ax.set_ylabel(y_label, fontsize=FONT_SIZE)

    x_ticks = np.arange(cdf_low, cdf_high + 1, 5) 
    ax.set_xticks(x_ticks)
    y_ticks = np.arange(0, 1.1, 0.2)
    ax.set_yticks(y_ticks)

    ax.legend(fontsize=LEGEND_SIZE , 
              loc='lower right',
              bbox_to_anchor=(1.03, -0.04),
              title=legend_title, 
              labelspacing=0.1, 
              borderpad=0.1,
              handletextpad=0.1
    )
    ax.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15, left=0.1)

    output_dir = os.path.join(BASE_DIR, video_name, lab_name)
    os.makedirs(output_dir, exist_ok=True)
    base_filename = "psnr_cdf_comparison"
    plt.savefig(os.path.join(output_dir, f'{base_filename}.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, f'{base_filename}.pdf'), bbox_inches='tight')
    plt.show()

if __name__ == '__main__':
    for video in VIDEO_NAMES:
        for lab in LAB_NAMES:
            plot_psnr_cdf(
                video_name=video,
                lab_name=lab,
                experiment_name=LOG_NAME,
                algorithms_config=ALGORITHMS_CONFIG,
                cdf_low=CDF_LOW,
                cdf_high=CDF_HIGH
            )