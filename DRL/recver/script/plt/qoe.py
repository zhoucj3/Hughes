import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

BASE_DIR = '/home/zcj/package/WebRTC/yuqian/yec/rtc_trans/results'
OUTPUT_DIR = os.path.join(BASE_DIR, 'Summary')

VIDEO_NAMES = ['BigBuckBunny', 'CSGO', 'RoastDuck']
ALGORITHMS = ['WebRTC', 'Pensieve', 'Mamba', 'HughesNN', 'Hughes']
CSV_FILENAME = 'qoe_summary.csv'

def generate_qoe_plot(network_condition):
    print(f"--- 开始处理网络环境: {network_condition} ---")

    # --- 2. 数据加载 ---
    qoe_data = {algo: [] for algo in ALGORITHMS}
    video_labels = []

    print(f"开始加载 {network_condition} 环境下的QoE数据...")
    for video in VIDEO_NAMES:
        file_path = os.path.join(BASE_DIR, video, CSV_FILENAME)
        try:
            df = pd.read_csv(file_path)
            df_net = df[df['Experiment'] == network_condition]

            if df_net.empty:
                print(f"警告: 在 {file_path} 中未找到 '{network_condition}' 的数据。")
                for algo in ALGORITHMS:
                    qoe_data[algo].append(0)
                video_labels.append(f"{video}\n(无数据)")
                continue

            video_labels.append(video)
            print(f"成功加载: {file_path}")
            for algo in ALGORITHMS:
                qoe_value = df_net[df_net['Algorithm'] == algo]['Average_QoE'].values[0]
                qoe_data[algo].append(qoe_value)

        except FileNotFoundError:
            print(f"错误: CSV文件未找到于 '{file_path}'。")
            for algo in ALGORITHMS:
                qoe_data[algo].append(0)
            video_labels.append(f"{video}\n(文件丢失)")
        except Exception as e:
            print(f"处理 {file_path} 时发生错误: {e}")
            for algo in ALGORITHMS:
                qoe_data[algo].append(0)
            video_labels.append(f"{video}\n(读取错误)")

    labels = video_labels
    x = np.arange(len(labels))
    width = 0.15

    fig, ax = plt.subplots(figsize=(12, 7))

    styles = {
        'WebRTC': {'display': 'WebRTC', 'color': 'dodgerblue', 'hatch': '////'},
        'Pensieve': {'display': 'Pensieve', 'color': 'orange', 'hatch': '+'},
        'Mamba': {'display': 'Mamba', 'color': 'red', 'hatch': '**'},
        'HughesNN': {'display': 'HughesNN', 'color': 'green', 'hatch': '--'},
        'Hughes': {'display': 'Hughes', 'color': 'purple', 'hatch': 'o'}
    }

    offsets = np.linspace(-width * (len(ALGORITHMS) - 1) / 2, width * (len(ALGORITHMS) - 1) / 2, len(ALGORITHMS))

    for i, algo in enumerate(ALGORITHMS):
        style = styles[algo]
        ax.bar(x + offsets[i], qoe_data[algo], width, color='white', edgecolor=style['color'], label=style['display'], align='center', hatch=style['hatch'])

    ax.set_ylabel(f'Average QoE', fontsize=38)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=38)
    ax.tick_params(axis='y', labelsize=38)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    fig.tight_layout()
    plt.legend(
        loc='lower center',
        bbox_to_anchor=(0.5, 0.98),
        ncol=len(ALGORITHMS),
        frameon=False,
        fontsize=28,
        labelspacing=0.1, 
        borderpad=0.1,
        handletextpad=0.1,
        columnspacing=0.1
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    output_filename_jpg = os.path.join(OUTPUT_DIR, f'qoe_comparison_{network_condition}.png')
    output_filename_pdf = os.path.join(OUTPUT_DIR, f'qoe_comparison_{network_condition}.pdf')
    plt.savefig(output_filename_jpg, bbox_inches='tight', dpi=300)
    plt.savefig(output_filename_pdf, bbox_inches='tight')
    plt.close(fig)

    print(f"✅ {network_condition} 环境的图表已保存至 '{OUTPUT_DIR}' 目录中。\n")

def generate_qoe_plot_avg():
    network_condition = 'avg'
    print(f"--- 开始处理网络环境: {network_condition} ---")

    qoe_data = {algo: [] for algo in ALGORITHMS}
    video_labels = []

    print(f"开始加载 4g 和 5g 环境下的QoE数据并计算平均值...")
    for video in VIDEO_NAMES:
        file_path = os.path.join(BASE_DIR, video, CSV_FILENAME)
        try:
            df = pd.read_csv(file_path)
            df_net_avg = df[df['Experiment'].isin(['4g', '5g'])]

            if df_net_avg.empty:
                print(f"警告: 在 {file_path} 中未找到 '4g' 或 '5g' 的数据。")
                for algo in ALGORITHMS:
                    qoe_data[algo].append(0)
                video_labels.append(f"{video}\n(无数据)")
                continue

            video_labels.append(video)
            print(f"成功加载并处理: {file_path}")
            
            for algo in ALGORITHMS:
                algo_qoe_avg = df_net_avg[df_net_avg['Algorithm'] == algo]['Average_QoE'].mean()
                if pd.isna(algo_qoe_avg):
                    algo_qoe_avg = 0
                qoe_data[algo].append(algo_qoe_avg)

        except FileNotFoundError:
            print(f"错误: CSV文件未找到于 '{file_path}'。")
            for algo in ALGORITHMS:
                qoe_data[algo].append(0)
            video_labels.append(f"{video}\n(文件丢失)")
        except Exception as e:
            print(f"处理 {file_path} 时发生错误: {e}")
            for algo in ALGORITHMS:
                qoe_data[algo].append(0)
            video_labels.append(f"{video}\n(读取错误)")

    labels = video_labels
    x = np.arange(len(labels))
    width = 0.15
    fig, ax = plt.subplots(figsize=(12, 7))
    styles = {
        'WebRTC': {'display': 'WebRTC', 'color': 'dodgerblue', 'hatch': '////'},
        'Pensieve': {'display': 'Pensieve', 'color': 'orange', 'hatch': '+'},
        'Mamba': {'display': 'Mamba', 'color': 'red', 'hatch': '**'},
        'HughesNN': {'display': 'HughesNN', 'color': 'green', 'hatch': '--'},
        'Hughes': {'display': 'Hughes', 'color': 'purple', 'hatch': 'o'}
    }
    offsets = np.linspace(-width * (len(ALGORITHMS) - 1) / 2, width * (len(ALGORITHMS) - 1) / 2, len(ALGORITHMS))

    for i, algo in enumerate(ALGORITHMS):
        style = styles[algo]
        ax.bar(x + offsets[i], qoe_data[algo], width, color='white', edgecolor=style['color'], label=style['display'], align='center', hatch=style['hatch'])

    ax.set_ylabel(f'Average QoE', fontsize=38)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=38)
    ax.tick_params(axis='y', labelsize=38)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    fig.tight_layout()
    plt.legend(
        loc='lower center',
        bbox_to_anchor=(0.5, 0.98),
        ncol=len(ALGORITHMS),
        frameon=False,
        fontsize=28,
        labelspacing=0.1, 
        borderpad=0.1,
        handletextpad=0.1,
        columnspacing=0.1
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_filename_jpg = os.path.join(OUTPUT_DIR, f'qoe_comparison_{network_condition}.png')
    output_filename_pdf = os.path.join(OUTPUT_DIR, f'qoe_comparison_{network_condition}.pdf')
    plt.savefig(output_filename_jpg, bbox_inches='tight', dpi=300)
    plt.savefig(output_filename_pdf, bbox_inches='tight')
    plt.close(fig)

    print(f"✅ {network_condition} 环境的图表已保存至 '{OUTPUT_DIR}' 目录中。\n")

if __name__ == '__main__':
    generate_qoe_plot('4g')
    generate_qoe_plot('5g')
    generate_qoe_plot_avg()
    print("所有处理完成。")