import numpy as np
import os
import csv
import collections
from itertools import zip_longest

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
    'fps': 'receiver_frame',
    'psnr': 'psnr',
    'resolution': 'frame_size'
}
ALPHA = 1.0
BETA = 1.0
GAMMA = -1.0

def parse_line_to_dict(line):
    parts = {}
    for part in line.split():
        if ':' in part:
            key, val = part.split(':', 1)
            try:
                parts[key] = int(val)
            except ValueError:
                parts[key] = val
    return parts

def calculate_fps_per_second(filepath):
    if not os.path.exists(filepath): return []
    
    per_second_fps = []
    start_time_ms, time_bucket_end_ms = 0, 1000
    frames_in_bucket = 0
    
    with open(filepath, 'r') as f:
        for line in f:
            try:
                if 'receive_finish=' not in line: continue
                ts_ms = int(line.split('receive_finish=')[-1])
                if start_time_ms == 0: start_time_ms = ts_ms
                
                relative_ts_ms = ts_ms - start_time_ms
                
                while relative_ts_ms >= time_bucket_end_ms:
                    per_second_fps.append(min(frames_in_bucket, 30))
                    frames_in_bucket = 0
                    time_bucket_end_ms += 1000
                
                frames_in_bucket += 1
            except (ValueError, IndexError):
                continue
                
    if frames_in_bucket > 0:
        per_second_fps.append(min(frames_in_bucket, 30))
        
    return per_second_fps

def calculate_psnr_resolution_per_second(psnr_path, frame_size_path):
    if not os.path.exists(psnr_path) or not os.path.exists(frame_size_path):
        return [], []

    psnr_map = {}
    try:
        with open(psnr_path, 'r') as f:
            for line in f:
                if line.startswith('index='):
                    parts = line.split(',')
                    index = int(parts[0].split('=')[1])
                    psnr = float(parts[1].split('=')[1].replace('dB', ''))
                    psnr_map[index] = psnr
    except (IOError, IndexError, ValueError):
        return [], []

    buckets = collections.defaultdict(list)
    start_time_ms = 0
    with open(frame_size_path, 'r') as f:
        for line in f:
            try:
                parts = parse_line_to_dict(line)
                if 'timestamp' not in parts or 'index' not in parts or 'height' not in parts:
                    continue
                
                ts_ms = parts['timestamp']
                if start_time_ms == 0: start_time_ms = ts_ms

                second_index = (ts_ms - start_time_ms) // 1000000
                if second_index >= 0:
                    buckets[second_index].append((parts['index'], parts['height']))
            except (ValueError, IndexError):
                continue

    per_second_psnr, per_second_resolution = [], []
    if not buckets: return [], []
    
    max_second = max(buckets.keys())
    for i in range(max_second + 1):
        frames = buckets.get(i)
        if not frames:
            if per_second_psnr:
                per_second_psnr.append(per_second_psnr[-1])
                per_second_resolution.append(per_second_resolution[-1])
            continue

        indices = [frame[0] for frame in frames]
        heights = [frame[1] for frame in frames]
        psnrs = [psnr_map[idx] for idx in indices if idx in psnr_map]

        if psnrs and heights:
            per_second_psnr.append(np.mean(psnrs))
            per_second_resolution.append(np.mean(heights))

    return per_second_psnr, per_second_resolution

def load_and_align_data(psnr_path, fps_path, resolution_path):
    print("  - [Debug] Calculating FPS from receiver_frame.txt...")
    fps_list = calculate_fps_per_second(fps_path)
    
    print("  - [Debug] Calculating PSNR/Resolution from frame_size.txt & psnr.txt...")
    psnr_list, res_list = calculate_psnr_resolution_per_second(psnr_path, resolution_path)

    if not all([fps_list, psnr_list, res_list]):
        return None, None, None
    
    min_len = min(len(fps_list), len(psnr_list), len(res_list))
    
    if min_len < 2:
        return None, None, None
    
    return psnr_list[:min_len], fps_list[:min_len], res_list[:min_len]

def calculate_qoe_metric(psnr_data, fps_data, resolution_data):
    if not all([psnr_data, fps_data, resolution_data]): return None, []
    if len(psnr_data) < 2: return None, []

    max_psnr = 30.0
    max_fps = 30.0
    max_res = 720.0

    qoe_scores = []
    for i in range(1, len(psnr_data)):
        qoe_i = (ALPHA * ((psnr_data[i] / max_psnr) + 2 * (resolution_data[i] / max_res))) \
            + (BETA * (fps_data[i] / max_fps)) \
            + (GAMMA * (abs(resolution_data[i] - resolution_data[i-1]) / max_res))
        qoe_scores.append(qoe_i)

    if not qoe_scores:
        return 0, []
        
    average_qoe = round(np.mean(qoe_scores), 2)
    return average_qoe, qoe_scores

def write_debug_data(filename, psnr_list, fps_list, res_list, qoe_list):
    header = ['Second_Index', 'Per_Second_PSNR', 'Per_Second_FPS', 'Per_Second_Resolution', 'Per_Step_QoE']
    
    qoe_list_aligned = ['N/A'] + (qoe_list or [])

    rows = zip_longest(
        range(len(psnr_list)),
        psnr_list or [],
        fps_list or [],
        res_list or [],
        qoe_list_aligned,
        fillvalue=' '
    )

    try:
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        print(f"  - [Debug] Intermediate data saved to '{filename}'")
    except IOError as e:
        print(f"  - [Debug] Error writing debug file: {e}")

if __name__ == '__main__':
    all_qoe_scores = {lab: {algo['display_name']: [] for algo in ALGORITHMS_CONFIG} for lab in LAB_NAMES}

    for video in VIDEO_NAMES:
        debug_dir = os.path.join(BASE_DIR, video, 'qoe_output')
        os.makedirs(debug_dir, exist_ok=True)
        output_csv_file = os.path.join(BASE_DIR, video, 'qoe_summary.csv')

        try:
            with open(output_csv_file, 'w', newline='') as csvfile:
                fieldnames = ['Experiment', 'Algorithm', 'Average_QoE']
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()

                print(f"开始处理视频 '{video}'. 结果将保存至 '{output_csv_file}'")
                print(f"使用QoE参数: ALPHA={ALPHA}, BETA={BETA}, GAMMA={GAMMA}")

                for lab in LAB_NAMES:
                    for algo in ALGORITHMS_CONFIG:
                        print(f"\n--- 正在处理: {video.strip('/')} - {lab} - {algo['display_name']} ---")
                        
                        psnr_path = os.path.join(BASE_DIR, video, lab, algo['id'], f"{LOG_FILENAMES['psnr']}.txt")
                        fps_path = os.path.join(BASE_DIR, video, lab, algo['id'], f"{LOG_FILENAMES['fps']}.txt")
                        resolution_path = os.path.join(BASE_DIR, video, lab, algo['id'], f"{LOG_FILENAMES['resolution']}.txt")

                        psnr_sec, fps_sec, res_sec = load_and_align_data(psnr_path, fps_path, resolution_path)
                        average_qoe, qoe_list = calculate_qoe_metric(psnr_sec, fps_sec, res_sec)
                        
                        if qoe_list:
                            all_qoe_scores[lab][algo['display_name']].extend(qoe_list)

                        if psnr_sec:
                            debug_filename = os.path.join(debug_dir, f"qoe_{lab}_{algo['id']}.csv")
                            write_debug_data(debug_filename, psnr_sec, fps_sec, res_sec, qoe_list)
                        
                        results = {
                            'Experiment': lab,
                            'Algorithm': algo['display_name'],
                            'Average_QoE': average_qoe if average_qoe is not None else 'N/A'
                        }
                        
                        writer.writerow(results)
                        print(f"已保存结果. 平均QoE: {results['Average_QoE']}")

                print(f"\n✅ 视频 '{video}' 处理完成. 数据已保存在 '{output_csv_file}'.")

        except IOError as e:
            print(f"文件写入错误: {e}")
        except Exception as e:
            print(f"发生意外错误: {e}")

    SUMMARY_DIR = os.path.join(BASE_DIR, 'Summary')
    os.makedirs(SUMMARY_DIR, exist_ok=True)
    summary_csv_path = os.path.join(SUMMARY_DIR, 'qoe_summary_avg.csv')

    print(f"\n==============================================================================")
    print(f"开始计算所有视频的平均QoE. 结果将保存至 '{summary_csv_path}'")

    try:
        with open(summary_csv_path, 'w', newline='') as csvfile:
            fieldnames = ['Experiment', 'Algorithm', 'Average_QoE']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()

            for lab in LAB_NAMES:
                for algo in ALGORITHMS_CONFIG:
                    algo_name = algo['display_name']
                    combined_qoe_list = all_qoe_scores[lab][algo_name]

                    if combined_qoe_list:
                        final_avg_qoe = round(np.mean(combined_qoe_list), 2)
                    else:
                        final_avg_qoe = 'N/A'
                    
                    writer.writerow({
                        'Experiment': lab,
                        'Algorithm': algo_name,
                        'Average_QoE': final_avg_qoe
                    })
            
            print(f"✅ 所有视频平均QoE计算完成. 数据已保存在 '{summary_csv_path}'.")
    
    except IOError as e:
        print(f"写入Summary文件时出错: {e}")
    except Exception as e:
        print(f"计算平均QoE时发生意外错误: {e}")