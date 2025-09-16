import matplotlib.pyplot as plt
import numpy as np
from pylab import mpl
import os

BASE_DIR = '/home/zcj/package/WebRTC/yuqian/yec/rtc_trans/results/'
SUMMARY_DIR = '/home/zcj/package/WebRTC/yuqian/yec/rtc_trans/results/Summary'
VIDEO_NAMES = ['BigBuckBunny/', 'CSGO/', 'RoastDuck/']
LAB_NAMES = ['5g/', '4g/'] 
LOG_NAME = 'pacer'
THRESHOLD_MS = 3600000
BAR_WIDTH = 0.35
FONT_NAME = 'Noto Sans CJK JP'

FONTSIZE = 62

ALGORITHMS_CONFIG = [
    {'id': 'webrtc', 'display_name': 'WR', 'hatch': '/'},
    {'id': 'pensieve', 'display_name': 'Pen', 'hatch': '-'},
    {'id': 'mamba', 'display_name': 'Mam', 'hatch': 'x'},
    {'id': 'hughes', 'display_name': 'HugN', 'hatch': '\\'},
    {'id': 'hughes_llm', 'display_name': 'Hug', 'hatch': '.'},
]

def setup_matplotlib_chinese_support(font_name=FONT_NAME):
    """设置Matplotlib以支持中文显示。"""
    try:
        mpl.rcParams['font.sans-serif'] = [font_name]
    except Exception as e:
        print(f"警告：设置字体 '{font_name}' 失败: {e}")
    mpl.rcParams['axes.unicode_minus'] = False

def load_and_process_data(filepath, threshold_seconds):
    if not os.path.exists(filepath):
        print(f"警告: 文件未找到 {filepath}")
        return None, None
    data_points = []
    with open(filepath, 'r') as f:
        for i, line in enumerate(f, 1):
            try:
                parts = line.split()
                yy_str = parts[-1]
                tt_str = line.split(':')[1].split(' ')[0]
                tt_sec = round(float(tt_str) / 1000, 3)
                yy_kbps = int(yy_str) / 1000
                if yy_kbps < 0:
                    print(f"警告: 在文件 {filepath} 第 {i} 行发现负比特率，已忽略: {line.strip()}")
                    continue
                data_points.append((tt_sec, yy_kbps))
            except (IndexError, ValueError) as e:
                print(f"警告: 解析文件 {filepath} 中的行时出错: '{line.strip()}'. 错误: {e}")
                continue
    if not data_points:
        print(f"警告: 文件 {filepath} 未加载到有效数据或数据为空。")
        return None, None
    data_points.sort(key=lambda x: x[0])
    x_coords, y_coords = [], []
    start_time_sec = data_points[0][0] 
    for tt_sec, yy_kbps in data_points:
        relative_time_sec = tt_sec - start_time_sec
        if relative_time_sec <= threshold_seconds:
            x_coords.append(relative_time_sec)
            y_coords.append(yy_kbps)
    if not x_coords or not y_coords:
        print(f"警告: 过滤后，文件 {filepath} 中没有在时间阈值内的数据。")
        return None, None
    return x_coords, y_coords


def calculate_bitrate_statistics(x_coords, y_coords_kbps):
    if len(x_coords) < 2 or len(y_coords_kbps) < 1:
        print("警告: 数据点不足，无法计算统计数据。")
        return 0, 0, 0
    time_intervals = np.diff(x_coords)
    bw_list_kbps = y_coords_kbps[:-1]
    if len(bw_list_kbps) != len(time_intervals):
        print("警告: 带宽列表与时间间隔长度不匹配，回退到简单平均。")
        if y_coords_kbps:
            avg_mbps = np.mean(y_coords_kbps) / 1000
            std_mbps = np.std(y_coords_kbps) / 1000
            p75_mbps = np.percentile(y_coords_kbps, 75) / 1000
            return np.round(avg_mbps, 2), np.round(std_mbps, 2), np.round(p75_mbps, 2)
        return 0, 0, 0
    bw_list_mbps = np.array(bw_list_kbps) / 1000
    try:
        total_time = np.sum(time_intervals)
        if total_time == 0:
            raise ZeroDivisionError
        average_bw_mbps = np.average(bw_list_mbps, weights=time_intervals)
        variance = np.average((bw_list_mbps - average_bw_mbps)**2, weights=time_intervals)
        std_deviation_mbps = np.sqrt(variance)
        percentile_75_mbps = np.percentile(bw_list_mbps, 75)
        return np.round(average_bw_mbps, 2), np.round(std_deviation_mbps, 2), np.round(percentile_75_mbps, 2)
    except ZeroDivisionError:
        print("警告: 时间间隔总和为零，回退到简单平均。")
        avg_mbps = np.mean(bw_list_mbps) if bw_list_mbps.any() else 0
        std_mbps = np.std(bw_list_mbps) if bw_list_mbps.any() else 0
        p75_mbps = np.percentile(bw_list_mbps, 75) if bw_list_mbps.any() else 0
        return np.round(avg_mbps, 2), np.round(std_mbps, 2), np.round(p75_mbps, 2)

def plot_average_bitrate_comparison(lab_name, experiment_name, algorithms_config, threshold_ms, bar_width, zh=False):
    """
    计算所有视频的平均比特率和标准差，并绘制柱状图。
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    setup_matplotlib_chinese_support()
    threshold_seconds = threshold_ms / 1000.0
    fig, ax = plt.subplots(figsize=(13, 9), dpi=300)

    plot_metrics = []
    for algo_conf in algorithms_config:
        video_avg_bws, video_std_devs = [], []
        print(f"\n--- 正在处理平均数据: {lab_name} - {algo_conf['display_name']} ---")
        for video_name in VIDEO_NAMES:
            filepath = os.path.join(BASE_DIR, video_name, lab_name, algo_conf['id'], f"{experiment_name}.txt")
            x_data, y_data_kbps = load_and_process_data(filepath, threshold_seconds)
            if x_data:
                avg_bw, std_dev, _ = calculate_bitrate_statistics(x_data, y_data_kbps)
                video_avg_bws.append(avg_bw)
                video_std_devs.append(std_dev)
        
        if not video_avg_bws:
            print(f"警告: {algo_conf['display_name']} 在 {lab_name} 场景下所有视频均无数据。")
            continue
            
        final_avg_bw = np.mean(video_avg_bws)
        final_std_dev = np.mean(video_std_devs)
        
        print(f"{algo_conf['display_name']} (所有视频平均): 平均比特率={final_avg_bw:.2f} Mbps, 平均标准差={final_std_dev:.2f} Mbps")
        
        plot_metrics.append({
            'avg_bw': final_avg_bw,
            'std_dev': final_std_dev,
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
    x_tick_labels = [m['label'] for m in plot_metrics]
    avg_bws = np.array([m['avg_bw'] for m in plot_metrics])
    std_devs = np.array([m['std_dev'] for m in plot_metrics])

    bars = ax.bar(bar_positions, avg_bws, bar_width, yerr=std_devs, capsize=5, color=colors, edgecolor='black')
    for bar, metric in zip(bars, plot_metrics):
        bar.set_hatch(metric['hatch'])
    ax.bar_label(bars, padding=3, fontsize=FONTSIZE, fmt='%.2f')

    y_label = '比特率 (Mbps)' if zh else 'Bitrate (Mbps)'
    ax.set_ylabel(y_label, fontsize=FONTSIZE)   
    ax.set_xticks(bar_positions)
    ax.set_xticklabels(x_tick_labels, fontsize=FONTSIZE)
    ax.tick_params(axis='y', labelsize=FONTSIZE)
    error_bar_tops = avg_bws + std_devs
    ax.set_ylim(bottom=0, top=np.max(error_bar_tops) * 1.15) 
    plt.tight_layout()

    os.makedirs(SUMMARY_DIR, exist_ok=True)
    base_filename = f"avg_bitrate_comparison_{lab_name.replace('/', '')}"
    if zh:
        base_filename += "_zh"
    plt.savefig(os.path.join(SUMMARY_DIR, f'{base_filename}.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(SUMMARY_DIR, f'{base_filename}.pdf'), bbox_inches='tight')
    print(f"\n平均比特率图像已保存到目录: {SUMMARY_DIR}")
    plt.show()

if __name__ == '__main__':
    for lab in LAB_NAMES:
        plot_average_bitrate_comparison(
            lab_name=lab,
            experiment_name=LOG_NAME,
            algorithms_config=ALGORITHMS_CONFIG,
            threshold_ms=THRESHOLD_MS,
            bar_width=BAR_WIDTH,
            zh=False
        )