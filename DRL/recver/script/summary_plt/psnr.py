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

SUMMARY_DIR = '/home/zcj/package/WebRTC/yuqian/yec/rtc_trans/results/Summary'

def plot_average_psnr_cdf(lab_name, experiment_name, algorithms_config, cdf_low, cdf_high, zh=False):
    """
    计算所有视频的平均PSNR并绘制CDF图。
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    setup_matplotlib_chinese_support()
    fig, ax = plt.subplots(figsize=(13, 9))
    plotted_data_exists = False

    colors = plt.colormaps['Set2'].colors

    for i, algo_conf in enumerate(algorithms_config):
        all_videos_psnr_data = []
        print(f"\n--- 正在处理平均数据: {lab_name} - {algo_conf['display_name']} ---")
        for video_name in VIDEO_NAMES:
            filepath = os.path.join(BASE_DIR, video_name, lab_name, algo_conf['id'], f"{experiment_name}.txt")
            psnr_data = load_and_process_psnr_data(filepath,
                                                   psnr_filter_lower_bound=algo_conf['filter_psnr_lower_bound'],
                                                   psnr_filter_upper_bound=algo_conf['filter_psnr_upper_bound'])
            if psnr_data:
                all_videos_psnr_data.extend(psnr_data)

        if not all_videos_psnr_data:
            print(f"警告: {algo_conf['display_name']} 在 {lab_name} 场景下所有视频均无数据。")
            continue
        
        avg_psnr = calculate_psnr_statistics(all_videos_psnr_data)
        print(f"{algo_conf['display_name']} 平均 PSNR (所有视频) = {avg_psnr} dB")

        ecdf = sm.distributions.ECDF(all_videos_psnr_data)
        cdf_x = np.linspace(cdf_low, cdf_high, 500)
        cdf_y = ecdf(cdf_x)
        
        ax.plot(cdf_x, cdf_y, linestyle=algo_conf['linestyle'], linewidth=LINE_WIDTH, color=colors[i], label=algo_conf['display_name'])
        plotted_data_exists = True

    if not plotted_data_exists:
        print(f"在 {lab_name} 场景下没有可绘制的聚合数据。")
        plt.close(fig)
        return

    ax.tick_params(labelsize=FONT_SIZE)
    x_label = 'PSNR (dB)'
    y_label = 'CDF'
    ax.set_xlabel(x_label, fontsize=FONT_SIZE)
    ax.set_ylabel(y_label, fontsize=FONT_SIZE)
    ax.set_xticks(np.arange(cdf_low, cdf_high + 1, 5))
    ax.set_yticks(np.arange(0, 1.1, 0.2))
    ax.legend(fontsize=LEGEND_SIZE, loc='lower right', bbox_to_anchor=(1.03, -0.04), labelspacing=0.1, borderpad=0.1, handletextpad=0.1)
    ax.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15, left=0.1)

    os.makedirs(SUMMARY_DIR, exist_ok=True)
    base_filename = f"avg_psnr_cdf_{lab_name}"
    plt.savefig(os.path.join(SUMMARY_DIR, f'{base_filename}.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(SUMMARY_DIR, f'{base_filename}.pdf'), bbox_inches='tight')
    print(f"平均PSNR图像已保存至: {SUMMARY_DIR}")
    plt.show()

if __name__ == '__main__':
    for lab in LAB_NAMES:
        plot_average_psnr_cdf(
            lab_name=lab,
            experiment_name=LOG_NAME,
            algorithms_config=ALGORITHMS_CONFIG,
            cdf_low=CDF_LOW,
            cdf_high=CDF_HIGH
        )