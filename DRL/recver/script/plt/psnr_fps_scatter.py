import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import pandas as pd
import numpy as np
import os

BASE_DIR = '/home/zcj/package/WebRTC/yuqian/yec/rtc_trans/results'
OUTPUT_DIR = os.path.join(BASE_DIR, 'Summary')

VIDEO_CONFIG = [
    {'id': 'BigBuckBunny', 'display_name': 'BigBuckBunny'},
    {'id': 'CSGO', 'display_name': 'CSGO'},
    {'id': 'RoastDuck', 'display_name': 'RoastDuck'}
]

ALGO_CONFIG = [
    {'id': 'WebRTC', 'display_name': 'WebRTC'},
    {'id': 'Pensieve', 'display_name': 'Pensieve'},
    {'id': 'Mamba', 'display_name': 'Mamba'},
    {'id': 'HughesNN', 'display_name': 'HughesNN'},
    {'id': 'Hughes', 'display_name': 'Hughes'}
]

CSV_FILENAME = 'metrics_summary.csv'

def generate_scatter_plot(network_condition):
    print(f"--- 开始为 {network_condition} 环境生成散点图 ---")

    all_data = []
    print("开始加载 metrics_summary.csv 文件...")
    for video_conf in VIDEO_CONFIG:
        video_id = video_conf['id']
        file_path = os.path.join(BASE_DIR, video_id, CSV_FILENAME)
        try:
            df = pd.read_csv(file_path)
            df['video'] = video_id # 添加一列来标识视频来源
            all_data.append(df)
            print(f"成功加载: {file_path}")
        except FileNotFoundError:
            print(f"错误: CSV文件未找到于 '{file_path}'。")
        except Exception as e:
            print(f"处理 {file_path} 时发生错误: {e}")
    
    if not all_data:
        print("未能加载任何数据，已跳过绘图。")
        return
        
    master_df = pd.concat(all_data)
    df_net = master_df[master_df['Experiment'] == network_condition]

    fig, ax = plt.subplots(figsize=(12, 8))

    video_colors = {
        'BigBuckBunny': 'dodgerblue',
        'CSGO': 'green',
        'RoastDuck': 'red'
    }
    algo_markers = {
        'WebRTC': 'o',      # Circle
        'Pensieve': 's',    # Square
        'Mamba': '^',       # Triangle Up
        'HughesNN': 'D',      # Diamond
        'Hughes': 'P'    # Plus (filled)
    }

    for algo_conf in ALGO_CONFIG:
        algo_id = algo_conf['id']
        algo_display = algo_conf['display_name']
        
        algo_df = df_net[df_net['Algorithm'] == algo_id]
        if algo_df.empty:
            continue

        point_colors = [video_colors[video_id] for video_id in algo_df['video']]
        
        ax.scatter(
            algo_df['Avg_PSNR_dB'],
            algo_df['Avg_FPS'],
            marker=algo_markers[algo_id],
            c=point_colors,
            label=algo_display,
            s=450,
            edgecolor='black',
            alpha=0.8
        )

    ax.tick_params(labelsize=38)

    ax.set_xlim(21.5, 28.5)
    ax.set_ylim(4, 26)
    
    ax.set_xticks(np.arange(21, 28.1, 1))
    ax.set_yticks(np.arange(5, 26.1, 5))

    ax.set_xlabel('Average PSNR (dB)', fontsize=38)
    ax.set_ylabel('Average FPS', fontsize=38)
    ax.grid(True, linestyle='--', alpha=0.6)
    
    shape_handles = [
        mlines.Line2D(
            [], [], color='black',
            marker=algo_markers[algo_conf['id']], 
            linestyle='None',
            markersize=18,           
            markerfacecolor='none',
            label=algo_conf['display_name']
        )
        for algo_conf in ALGO_CONFIG
    ]
    shape_legend = ax.legend(
        handles=shape_handles,
        bbox_to_anchor=(0.68, 0.55),
        loc='upper left', 
        fontsize=28,
        labelspacing=0, 
        borderpad=0,
        handletextpad=0,
        columnspacing=0,
    )
    
    
    color_handles = [mlines.Line2D([], [], color=video_colors[v['id']], marker='s', linestyle='None',
                                  markersize=18, label=v['display_name']) for v in VIDEO_CONFIG]
    color_legend = ax.legend(handles=color_handles, 
                            #  title='Videos', 
                             loc='lower right', 
                             fontsize=28,
                             labelspacing=0, 
                             borderpad=0,
                             handletextpad=0,
                             columnspacing=0
                    )
    
    ax.add_artist(shape_legend)
    
    fig.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_filename_jpg = os.path.join(OUTPUT_DIR, f'psnr_vs_fps_{network_condition}.png')
    output_filename_pdf = os.path.join(OUTPUT_DIR, f'psnr_vs_fps_{network_condition}.pdf')
    
    plt.savefig(output_filename_jpg, bbox_inches='tight', dpi=300)
    plt.savefig(output_filename_pdf, bbox_inches='tight')
    plt.close(fig)

    print(f"✅ {network_condition} 环境的散点图已保存至 '{OUTPUT_DIR}' 目录中。\n")

def generate_scatter_plot_avg():
    network_condition = 'avg'
    print(f"--- 开始为 {network_condition} 环境生成散点图 ---")

    all_data = []
    print("开始加载 metrics_summary.csv 文件...")
    for video_conf in VIDEO_CONFIG:
        video_id = video_conf['id']
        file_path = os.path.join(BASE_DIR, video_id, CSV_FILENAME)
        try:
            df = pd.read_csv(file_path)
            df['video'] = video_id
            all_data.append(df)
            print(f"成功加载: {file_path}")
        except FileNotFoundError:
            print(f"错误: CSV文件未找到于 '{file_path}'。")
        except Exception as e:
            print(f"处理 {file_path} 时发生错误: {e}")
    
    if not all_data:
        print("未能加载任何数据，已跳过绘图。")
        return
        
    master_df = pd.concat(all_data)
    
    df_4g_5g = master_df[master_df['Experiment'].isin(['4g', '5g'])]
    
    df_net = df_4g_5g.groupby(['video', 'Algorithm']).agg(
        Avg_PSNR_dB=('Avg_PSNR_dB', 'mean'),
        Avg_FPS=('Avg_FPS', 'mean')
    ).reset_index()

    fig, ax = plt.subplots(figsize=(12, 8))

    video_colors = {
        'BigBuckBunny': 'dodgerblue',
        'CSGO': 'green',
        'RoastDuck': 'red'
    }
    algo_markers = {
        'WebRTC': 'o',
        'Pensieve': 's',
        'Mamba': '^',
        'HughesNN': 'D',
        'Hughes': 'P'
    }

    for algo_conf in ALGO_CONFIG:
        algo_id = algo_conf['id']
        algo_display = algo_conf['display_name']
        
        algo_df = df_net[df_net['Algorithm'] == algo_id]
        if algo_df.empty:
            continue

        point_colors = [video_colors[video_id] for video_id in algo_df['video']]
        
        ax.scatter(
            algo_df['Avg_PSNR_dB'],
            algo_df['Avg_FPS'],
            marker=algo_markers[algo_id],
            c=point_colors,
            label=algo_display,
            s=450,
            edgecolor='black',
            alpha=0.8
        )

    ax.tick_params(labelsize=38)

    ax.set_xlim(21.5, 28.5)
    ax.set_ylim(4, 26)
    ax.set_xticks(np.arange(21, 28.1, 1))
    ax.set_yticks(np.arange(5, 26.1, 5))

    ax.set_xlabel('Average PSNR (dB)', fontsize=38)
    ax.set_ylabel('Average FPS', fontsize=38)
    ax.grid(True, linestyle='--', alpha=0.6)
    
    shape_handles = [
        mlines.Line2D(
            [], [], color='black',
            marker=algo_markers[algo_conf['id']], 
            linestyle='None',
            markersize=18,           
            markerfacecolor='none',
            label=algo_conf['display_name']
        )
        for algo_conf in ALGO_CONFIG
    ]
    shape_legend = ax.legend(
        handles=shape_handles,
        bbox_to_anchor=(0.68, 0.55),
        loc='upper left', 
        fontsize=28,
        labelspacing=0, 
        borderpad=0,
        handletextpad=0,
        columnspacing=0,
    )
    
    color_handles = [mlines.Line2D([], [], color=video_colors[v['id']], marker='s', linestyle='None',
                                  markersize=18, label=v['display_name']) for v in VIDEO_CONFIG]
    color_legend = ax.legend(handles=color_handles, 
                             loc='lower right', 
                             fontsize=28,
                             labelspacing=0, 
                             borderpad=0,
                             handletextpad=0,
                             columnspacing=0
                    )
    
    ax.add_artist(shape_legend)
    
    fig.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_filename_jpg = os.path.join(OUTPUT_DIR, f'psnr_vs_fps_{network_condition}.png')
    output_filename_pdf = os.path.join(OUTPUT_DIR, f'psnr_vs_fps_{network_condition}.pdf')
    
    plt.savefig(output_filename_jpg, bbox_inches='tight', dpi=300)
    plt.savefig(output_filename_pdf, bbox_inches='tight')
    plt.close(fig)

    print(f"✅ {network_condition} 环境的散点图已保存至 '{OUTPUT_DIR}' 目录中。\n")

if __name__ == '__main__':
    generate_scatter_plot('4g')
    generate_scatter_plot('5g')
    generate_scatter_plot_avg()
    print("所有处理完成。")