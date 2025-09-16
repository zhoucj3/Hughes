import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
from pylab import mpl
import os

BASE_DIR = '/home/zcj/package/WebRTC/yuqian/yec/rtc_trans/results'
VIDEO_NAMES = ['BigBuckBunny/', 'CSGO/', 'RoastDuck/']
LAB_NAMES = ['5g', '4g']
LOG_NAME = 'receiver_frame'
CDF_LOW = 10
CDF_HIGH = 40
FONT_NAME = 'Noto Sans CJK JP'

FONT_SIZE = 62
LEGEND_SIZE = 42
LINE_WIDTH = 5

ALGORITHMS_CONFIG = [
    {'id': 'webrtc', 'display_name': 'WebRTC', 'linestyle': '--'},
    {'id': 'pensieve', 'display_name': 'Pensieve', 'linestyle': '-.'},
    {'id': 'mamba', 'display_name': 'Mamba', 'linestyle': ':'},
    {'id': 'hughes', 'display_name': 'HughesNN', 'linestyle': '-'},
    {'id': 'hughes_llm', 'display_name': 'Hughes', 'linestyle': '-'},
]

def setup_matplotlib_chinese_support(font_name=FONT_NAME):
    try:
        mpl.rcParams['font.sans-serif'] = [font_name]
    except Exception:
        print(f"警告：设置字体 '{font_name}' 失败。")
    mpl.rcParams['axes.unicode_minus'] = False

def load_and_process_frame_data(filepath):
    if not os.path.exists(filepath): return []
    fps_list, time_counter, fps_counter, start_time = [], 1, 0, 0
    with open(filepath, 'r') as f:
        for line in f:
            try:
                if line.startswith('receive_start='):
                    current_ts = int(line.split('receive_finish=')[-1])
                    if start_time == 0: start_time = current_ts
                    if current_ts - start_time <= time_counter * 1000:
                        fps_counter += 1
                    else:
                        fps_list.append(fps_counter)
                        fps_counter = 1
                        time_counter += 1
            except (IndexError, ValueError): continue
    if fps_counter > 0: fps_list.append(fps_counter)
    return fps_list

def calculate_statistics(data_list):
    if not data_list: return 0
    return np.round(np.mean(data_list), 2)

def plot_frame_rate_cdf(video_name, lab_name, experiment_name, algorithms_config, cdf_low, cdf_high, zh=False):
    plt.style.use('seaborn-v0_8-whitegrid')
    setup_matplotlib_chinese_support()
    fig, ax = plt.subplots(figsize=(13, 9))
    plotted_data_exists = False

    num_lines = len(algorithms_config)
    colors = plt.colormaps['Set2'].colors

    for i, algo_conf in enumerate(algorithms_config):
        filepath = os.path.join(BASE_DIR, video_name, lab_name, algo_conf['id'], f"{experiment_name}.txt")
        print(f"\n--- 正在处理: {lab_name} - {algo_conf['display_name']} ---")
        fps_data = load_and_process_frame_data(filepath)
        if not fps_data:
            continue
        
        avg_fps = calculate_statistics(fps_data)
        print(f"{algo_conf['display_name']} 平均帧率 = {avg_fps} fps")

        ecdf = sm.distributions.ECDF(fps_data)
        cdf_x = np.linspace(cdf_low, cdf_high, 500)
        cdf_y = ecdf(cdf_x)
        
        ax.plot(cdf_x, cdf_y, linestyle=algo_conf['linestyle'], linewidth=LINE_WIDTH, color=colors[i], label=algo_conf['display_name'])
        plotted_data_exists = True

    if not plotted_data_exists:
        return

    ax.tick_params(labelsize=FONT_SIZE)
    x_label = 'Frame Rate (fps)'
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
    base_filename = "fps_cdf_comparison"
    plt.savefig(os.path.join(output_dir, f'{base_filename}.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, f'{base_filename}.pdf'), bbox_inches='tight')
    plt.show()

if __name__ == '__main__':
    for video in VIDEO_NAMES:
        for lab in LAB_NAMES:
            plot_frame_rate_cdf(
                video_name = video,
                lab_name=lab,
                experiment_name=LOG_NAME,
                algorithms_config=ALGORITHMS_CONFIG,
                cdf_low=CDF_LOW,
                cdf_high=CDF_HIGH
            )