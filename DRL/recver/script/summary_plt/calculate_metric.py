import numpy as np
import os
import csv

BASE_DIR = '/home/zcj/package/WebRTC/yuqian/yec/rtc_trans/results'
VIDEO_NAMES = ['BigBuckBunny/', 'CSGO/', 'RoastDuck/']
LAB_NAMES = ['5g', '4g']

ALGORITHMS_CONFIG = [
    {'id': 'webrtc', 'display_name': 'WebRTC'},
    {'id': 'pensieve', 'display_name': 'Pensieve'},
    {'id': 'mamba', 'display_name': 'Mamba'},
    {'id': 'hughes', 'display_name': 'HughesNN'},
    {'id': 'hughes_llm', 'display_name': 'Hughes'},
]

LOG_FILENAMES = {
    'bitrate': 'pacer',
    'rtt': 'rtt',
    'loss': 'packet loss',
    'fps': 'receiver_frame',
    'psnr': 'psnr',
    'resolution': 'frame_size'
}
BITRATE_THRESHOLD_MS = 3600000

def load_and_process_bitrate_data(filepath, threshold_seconds):
    if not os.path.exists(filepath): return None, None
    data_points = []
    with open(filepath, 'r') as f:
        for line in f:
            try:
                parts = line.split()
                tt_sec = round(float(line.split(':')[1].split(' ')[0]) / 1000, 3)
                yy_kbps = int(parts[-1]) / 1000
                if yy_kbps >= 0: data_points.append((tt_sec, yy_kbps))
            except (IndexError, ValueError): continue
    if not data_points: return None, None
    data_points.sort(key=lambda x: x[0])
    x_coords, y_coords = [], []
    start_time_sec = data_points[0][0]
    for tt_sec, yy_kbps in data_points:
        if tt_sec - start_time_sec <= threshold_seconds:
            x_coords.append(tt_sec - start_time_sec)
            y_coords.append(yy_kbps)
    return x_coords, y_coords if x_coords and y_coords else (None, None)

def calculate_bitrate_statistics(x_coords, y_coords_kbps):
    if len(x_coords) < 2: return 0, 0, 0
    time_intervals = np.diff(x_coords)
    bw_list_mbps = np.array(y_coords_kbps[:-1]) / 1000
    try:
        avg = np.average(bw_list_mbps, weights=time_intervals)
        var = np.average((bw_list_mbps - avg)**2, weights=time_intervals)
        std = np.sqrt(var)
        p75 = np.percentile(bw_list_mbps, 75)
        return round(avg, 2), round(std, 2), round(p75, 2)
    except ZeroDivisionError: return 0, 0, 0

def load_and_process_rtt_data(filepath):
    if not os.path.exists(filepath): return None
    y_rtt_values_ms = []
    with open(filepath, 'r') as f:
        for line in f:
            try:
                y_rtt_values_ms.append(int(line.split()[-1]))
            except (IndexError, ValueError): continue
    return y_rtt_values_ms if y_rtt_values_ms else None

def calculate_rtt_statistics(y_rtt_values_ms):
    if not y_rtt_values_ms: return 0
    filtered_rtt_values = [rtt for rtt in y_rtt_values_ms if rtt <= 2000]
    if not filtered_rtt_values: return 0
    return round(np.mean(filtered_rtt_values), 2)

def load_and_process_packet_loss_data(filepath):
    if not os.path.exists(filepath): return None, None
    x_coords, y_coords_percent = [], []
    start_time_sec, first_line = 0, True
    with open(filepath, 'r') as f:
        for line in f:
            try:
                parts = line.split()
                timestamp_ms_str = line.split(':')[1].split(' ')[0]
                current_time_sec = round(float(timestamp_ms_str) / 1000, 3)
                loss_percent = float(parts[-1]) / 256 * 100
                if first_line:
                    start_time_sec = current_time_sec
                    first_line = False
                x_coords.append(current_time_sec - start_time_sec)
                y_coords_percent.append(loss_percent)
            except (IndexError, ValueError): continue
    return (x_coords, y_coords_percent) if x_coords and y_coords_percent else (None, None)

def calculate_loss_statistics(x_coords, y_coords_percent):
    if not y_coords_percent or len(x_coords) < 2:
        return 0, 0
    
    time_intervals = np.diff(x_coords)
    loss_values = y_coords_percent[:-1]

    try:
        average_loss = np.average(loss_values, weights=time_intervals)
    except ZeroDivisionError:
        average_loss = np.mean(loss_values)
    
    zero_loss_duration = np.sum(time_intervals[np.array(loss_values) == 0])
    total_duration = np.sum(time_intervals)
    
    zero_loss_percentage = (zero_loss_duration / total_duration) * 100 if total_duration > 0 else 0
    
    return round(average_loss, 2), round(zero_loss_percentage, 2)

def load_and_process_frame_data(filepath):
    if not os.path.exists(filepath): return None
    fps_list, start_time, fps_counter, time_counter = [], 0, 0, 1
    with open(filepath, 'r') as f:
        for line in f:
            try:
                if line.startswith('receive_start='):
                    ts = int(line.split('receive_finish=')[-1])
                    if start_time == 0: start_time = ts
                    if ts - start_time <= time_counter * 1000:
                        fps_counter += 1
                    else:
                        fps_list.append(fps_counter)
                        fps_counter, time_counter = 1, time_counter + 1
            except (IndexError, ValueError): continue
    if fps_counter > 0: fps_list.append(fps_counter)
    return fps_list if fps_list else None

def calculate_average_fps(fps_list):
    if not fps_list: return 0
    capped_fps_list = [min(fps, 30) for fps in fps_list]
    return round(np.mean(capped_fps_list), 2)

def load_and_process_psnr_data(filepath):
    if not os.path.exists(filepath): return None
    psnr_values = []
    with open(filepath, 'r') as f:
        for line in f:
            try:
                if line.startswith('index='):
                    psnr_values.append(float(line.split('psnr=')[-1].split('dB')[0]))
            except (IndexError, ValueError): continue
    return psnr_values if psnr_values else None

def calculate_average_psnr(psnr_values):
    if not psnr_values: return 0
    return round(np.mean(psnr_values), 2)

def load_and_process_resolution_data(filepath):
    if not os.path.exists(filepath): return None
    resolutions = []
    with open(filepath, 'r') as f:
        for line in f:
            try:
                parts = {p.split(':')[0]: int(p.split(':')[1]) for p in line.split() if ':' in p}
                if 'width' in parts and 'height' in parts:
                    resolutions.append(parts['height'])
            except (IndexError, ValueError): continue
    return resolutions if resolutions else None

def calculate_average_resolution(resolutions):
    if not resolutions: return 0
    return round(np.mean(resolutions),2)

if __name__ == '__main__':
    all_video_results = []

    for video in VIDEO_NAMES:
        output_csv_file = os.path.join(BASE_DIR, video, 'metrics_summary.csv')
        current_video_results_by_algo = {algo['display_name']: [] for algo in ALGORITHMS_CONFIG}

        try:
            with open(output_csv_file, 'w', newline='') as csvfile:
                fieldnames = [
                    'Experiment', 'Algorithm', 'Avg_Bitrate_Mbps', 'Std_Bitrate_Mbps',
                    'P75_Bitrate_Mbps', 'Avg_RTT_ms', 'Avg_Loss_Percent', 'Zero_Loss_Time_Percent',
                    'Avg_FPS', 'Avg_PSNR_dB', 'Avg_Resolution_Pixels'
                ]
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()

                print(f"开始处理视频 '{video}'. 结果将保存至 '{output_csv_file}'")

                for lab in LAB_NAMES:
                    for algo in ALGORITHMS_CONFIG:
                        
                        results = {'Experiment': lab, 'Algorithm': algo['display_name']}

                        bitrate_path = os.path.join(BASE_DIR, video, lab, algo['id'], f"{LOG_FILENAMES['bitrate']}.txt")
                        x_br, y_br = load_and_process_bitrate_data(bitrate_path, BITRATE_THRESHOLD_MS / 1000.0)
                        if x_br:
                            avg_br, std_br, p75_br = calculate_bitrate_statistics(x_br, y_br)
                            results.update({'Avg_Bitrate_Mbps': avg_br, 'Std_Bitrate_Mbps': std_br, 'P75_Bitrate_Mbps': p75_br})
                        else:
                            results.update({'Avg_Bitrate_Mbps': 'N/A', 'Std_Bitrate_Mbps': 'N/A', 'P75_Bitrate_Mbps': 'N/A'})

                        rtt_path = os.path.join(BASE_DIR, video, lab, algo['id'], f"{LOG_FILENAMES['rtt']}.txt")
                        rtt_data = load_and_process_rtt_data(rtt_path)
                        results['Avg_RTT_ms'] = calculate_rtt_statistics(rtt_data) if rtt_data else 'N/A'
                        
                        loss_path = os.path.join(BASE_DIR, video, lab, algo['id'], f"{LOG_FILENAMES['loss']}.txt")
                        x_loss, y_loss = load_and_process_packet_loss_data(loss_path)
                        if x_loss:
                            avg_loss, zero_loss_pct = calculate_loss_statistics(x_loss, y_loss)
                            results.update({'Avg_Loss_Percent': avg_loss, 'Zero_Loss_Time_Percent': zero_loss_pct})
                        else:
                            results.update({'Avg_Loss_Percent': 'N/A', 'Zero_Loss_Time_Percent': 'N/A'})

                        fps_path = os.path.join(BASE_DIR, video, lab, algo['id'], f"{LOG_FILENAMES['fps']}.txt")
                        fps_data = load_and_process_frame_data(fps_path)
                        results['Avg_FPS'] = calculate_average_fps(fps_data) if fps_data else 'N/A'
                        
                        psnr_path = os.path.join(BASE_DIR, video, lab, algo['id'], f"{LOG_FILENAMES['psnr']}.txt")
                        psnr_data = load_and_process_psnr_data(psnr_path)
                        results['Avg_PSNR_dB'] = calculate_average_psnr(psnr_data) if psnr_data else 'N/A'

                        resolution_path = os.path.join(BASE_DIR, video, lab, algo['id'], f"{LOG_FILENAMES['resolution']}.txt")
                        resolution_data = load_and_process_resolution_data(resolution_path)
                        results['Avg_Resolution_Pixels'] = calculate_average_resolution(resolution_data) if resolution_data else 'N/A'
                        
                        writer.writerow(results)
                        current_video_results_by_algo[algo['display_name']].append(results)
                        all_video_results.append(results)

                print(f"\n为视频 '{video}' 计算4g/5g平均指标...")
                for algo_name, lab_results in current_video_results_by_algo.items():
                    avg_row = {'Experiment': 'Average', 'Algorithm': algo_name}
                    for key in fieldnames[2:]:
                        values = [res[key] for res in lab_results if res[key] != 'N/A']
                        if values:
                            avg_row[key] = round(np.mean(values), 2)
                        else:
                            avg_row[key] = 'N/A'
                    writer.writerow(avg_row)
                print(f"✅ 视频 '{video}' 处理完成. 数据已保存至 '{output_csv_file}'.")

        except IOError as e:
            print(f"文件写入错误: {e}")
        except Exception as e:
            print(f"发生意外错误: {e}")

    SUMMARY_DIR = os.path.join(BASE_DIR, 'Summary')
    os.makedirs(SUMMARY_DIR, exist_ok=True)
    summary_csv_path = os.path.join(SUMMARY_DIR, 'metrics_summary_avg.csv')

    print(f"\n==============================================================================")
    print(f"开始计算所有视频的平均指标. 结果将保存至 '{summary_csv_path}'")

    try:
        with open(summary_csv_path, 'w', newline='') as csvfile:
            fieldnames = [
                'Experiment', 'Algorithm', 'Avg_Bitrate_Mbps', 'Std_Bitrate_Mbps',
                'P75_Bitrate_Mbps', 'Avg_RTT_ms', 'Avg_Loss_Percent', 'Zero_Loss_Time_Percent',
                'Avg_FPS', 'Avg_PSNR_dB', 'Avg_Resolution_Pixels'
            ]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()

            summary_lab_results = []
            
            for lab in LAB_NAMES:
                for algo in ALGORITHMS_CONFIG:
                    summary_row = {'Experiment': lab, 'Algorithm': algo['display_name']}
                    
                    for key in fieldnames[2:]:
                        values = [
                            res[key] for res in all_video_results 
                            if res['Experiment'] == lab and res['Algorithm'] == algo['display_name'] and res[key] != 'N/A'
                        ]
                        
                        if values:
                            summary_row[key] = round(np.mean(values), 2)
                        else:
                            summary_row[key] = 'N/A'
                    writer.writerow(summary_row)
                    summary_lab_results.append(summary_row)
            
            print("\n正在计算4g/5g环境的总平均指标...")
            for algo in ALGORITHMS_CONFIG:
                algo_name = algo['display_name']
                final_avg_row = {'Experiment': 'Average', 'Algorithm': algo_name}
                
                for key in fieldnames[2:]:
                    values = [
                        res[key] for res in summary_lab_results 
                        if res['Algorithm'] == algo_name and res[key] != 'N/A'
                    ]
                    if values:
                        final_avg_row[key] = round(np.mean(values), 2)
                    else:
                        final_avg_row[key] = 'N/A'
                writer.writerow(final_avg_row)
            
            print(f"✅ 所有视频平均指标计算完成. 数据已保存在 '{summary_csv_path}'.")

    except IOError as e:
        print(f"写入Summary文件时出错: {e}")
    except Exception as e:
        print(f"计算平均指标时发生意外错误: {e}")