# -*- coding: utf-8 -*-
import argparse
import os
import sys
import time
import json
import csv
import ast
import random
import threading
import concurrent.futures

# 科学计算与数据处理
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
import psutil
import pynvml
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import imutils
import skimage.feature as feature

try:
    from models.networking_head import NetworkingHead
    from models.low_rank import peft_model
    from models.pipeline import Pipeline
    from utils.plms_utils import load_plm
    from config import cfg
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    print("\033[93m警告: 未找到LLM相关模块，LLM性能测试将不可用。\033[0m")

class SimpleClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleClassifier, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return x

class CalDiff:
    def __init__(self):
        self.pixel_thresh_low_bound = 21
        self.area_blur_rad = 11
        self.area_blur_var = 0
        self.edge_blur_rad = 11
        self.edge_blur_var = 0
        self.edge_canny_low = 101
        self.edge_canny_high = 255
        self.edge_thresh_low_bound = 21
        self.corner_block_size = 5
        self.corner_ksize = 3
        self.corner_k = 0.05
        self.hist_nb_bins = 32
        self.hog_resize = 512
        self.hog_orientations = 10
        self.hog_pixel_cell = 5
        self.hog_cell_block = 2
        self.surf_hessian_thresh = 400

    def Pixel_Diff(self, frame, prev_frame):
        total_pixels = frame.shape[0] * frame.shape[1]
        frame_diff = cv2.absdiff(frame, prev_frame)
        frame_diff = cv2.cvtColor(frame_diff, cv2.COLOR_BGR2GRAY)
        frame_diff = cv2.threshold(frame_diff, self.pixel_thresh_low_bound, 255, cv2.THRESH_BINARY)[1]
        changed_pixels = cv2.countNonZero(frame_diff)
        fraction_changed = changed_pixels / total_pixels
        return fraction_changed

    def Area_Feature(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (self.area_blur_rad, self.area_blur_rad), self.area_blur_var)
        return blur

    def Area_Diff(self, frame, prev_frame):
        frame = self.Area_Feature(frame)
        prev_frame = self.Area_Feature(prev_frame)
        total_pixels = frame.shape[0] * frame.shape[1]
        frame_delta = cv2.absdiff(frame, prev_frame)
        thresh = cv2.threshold(frame_delta, 21, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None)
        contours = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = imutils.grab_contours(contours)
        if not contours:
            return 0.0
        return max([cv2.contourArea(c) / total_pixels for c in contours])

    def Edge_Feature(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (self.edge_blur_rad, self.edge_blur_rad), self.edge_blur_var)
        edge = cv2.Canny(blur, self.edge_canny_low, self.edge_canny_high)
        return edge

    def Edge_Diff(self, frame, prev_frame):
        edge = self.Edge_Feature(frame)
        prev_edge = self.Edge_Feature(prev_frame)
        total_pixels = edge.shape[0] * edge.shape[1]
        frame_diff = cv2.absdiff(edge, prev_edge)
        frame_diff = cv2.threshold(frame_diff, self.edge_thresh_low_bound, 255, cv2.THRESH_BINARY)[1]
        changed_pixels = cv2.countNonZero(frame_diff)
        fraction_changed = changed_pixels / total_pixels
        return fraction_changed

    def Corner_Feature(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corner = cv2.cornerHarris(gray, self.corner_block_size, self.corner_ksize, self.corner_k)
        corner = cv2.dilate(corner, None)
        return corner

    def Corner_Diff(self, frame, prev_frame):
        corner = self.Corner_Feature(frame)
        prev_corner = self.Corner_Feature(prev_frame)
        total_pixels = corner.shape[0] * corner.shape[1]
        frame_diff = cv2.absdiff(corner, prev_corner)
        changed_pixels = cv2.countNonZero(frame_diff)
        fraction_changed = changed_pixels / total_pixels
        return fraction_changed
        
    def Hist_Feature(self, frame):
        nb_channels = frame.shape[-1]
        hist = np.zeros((self.hist_nb_bins * nb_channels, 1), dtype='float32')
        for i in range(nb_channels):
            hist[i * self.hist_nb_bins: (i + 1) * self.hist_nb_bins] = \
                cv2.calcHist(frame, [i], None, [self.hist_nb_bins], [0, 256])
        hist = cv2.normalize(hist, hist)
        return hist
    
    def Hist_Diff(self, frame, prev_frame):
        frame = self.Hist_Feature(frame)
        prev_frame = self.Hist_Feature(prev_frame)
        return cv2.compareHist(frame, prev_frame, cv2.HISTCMP_CHISQR)

# 创建一个全局的CalDiff实例，避免在循环中重复创建对象，提高效率。
caldiff_instance = CalDiff()

def get_feature_no_ffmpeg(video_name, current_height, current_fps, current_index, frame_base_path):
    max_index = 300
    path = os.path.join(frame_base_path, video_name, f"{current_height}P")
    img_paths = []
    start_index = current_index + 1
    if start_index + current_fps - 1 > max_index:
        end_index = (start_index + current_fps - 1) % max_index
        for i in range(start_index, max_index + 1):
            img_paths.append(os.path.join(path, f'frame_{str(i).zfill(3)}.png'))
        for i in range(1, end_index + 1):
            img_paths.append(os.path.join(path, f'frame_{str(i).zfill(3)}.png'))
    else:
        end_index = start_index + current_fps - 1
        for i in range(start_index, end_index + 1):
            img_paths.append(os.path.join(path, f'frame_{str(i).zfill(3)}.png'))

    pixel_diff, area_diff, edge_diff, hist_diff, surf_diff = [], [], [], [], []
    prev_frame = cv2.imread(img_paths[0])
    if prev_frame is None: raise FileNotFoundError(f"无法读取图片: {img_paths[0]}")
    
    for i in range(1, len(img_paths)):
        frame = cv2.imread(img_paths[i])
        if frame is None: continue
        pixel_diff.append(caldiff_instance.Pixel_Diff(frame, prev_frame))
        area_diff.append(caldiff_instance.Area_Diff(frame, prev_frame))
        edge_diff.append(caldiff_instance.Edge_Diff(frame, prev_frame))
        hist_diff.append(caldiff_instance.Hist_Diff(frame, prev_frame))
        # surf_diff is slow, you can enable it if needed
        # surf_diff.append(caldiff_instance.SURF_Diff(frame, prev_frame))
        prev_frame = frame
    return (np.mean(pixel_diff), np.mean(area_diff), np.mean(edge_diff), 
            np.mean(hist_diff), 0.0) # np.mean(surf_diff)


class ResourceMonitor:
    def __init__(self, interval=0.2):
        self.interval = interval; self._stop_event = threading.Event(); self.data = []; self.process = psutil.Process(os.getpid())
        try:
            pynvml.nvmlInit(); self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0); self.gpu_available = True
        except pynvml.NVMLError:
            print(f"\033[93m警告: NVML 初始化失败。\033[0m"); self.gpu_available = False
        self.disk_io_start = psutil.disk_io_counters()
    def start(self):
        self.start_time = time.time(); self.monitor_thread = threading.Thread(target=self._collect_data, daemon=True); self.monitor_thread.start()
        print(f"✅ 资源监控已启动 (间隔: {self.interval}s)...")
    def stop(self):
        self._stop_event.set()
        if hasattr(self, 'monitor_thread'): self.monitor_thread.join(timeout=self.interval * 2)
        if self.gpu_available: pynvml.nvmlShutdown()
        print("🛑 资源监控已停止。"); return pd.DataFrame(self.data)
    def _collect_data(self):
        while not self._stop_event.is_set():
            current_time = time.time() - self.start_time
            with self.process.oneshot():
                cpu_percent = self.process.cpu_percent(); mem_used_gb = self.process.memory_info().rss / (1024**3)

            disk_io_now = psutil.disk_io_counters()
            read_mb = (disk_io_now.read_bytes - self.disk_io_start.read_bytes) / (1024**2)
            write_mb = (disk_io_now.write_bytes - self.disk_io_start.write_bytes) / (1024**2)

            gpu_mem_used_gb, gpu_utilization = 0, 0
            if self.gpu_available:
                try:
                    gpu_info = pynvml.nvmlDeviceGetMemoryInfo(self.gpu_handle); gpu_mem_used_gb = gpu_info.used / (1024**3)
                    gpu_utilization = pynvml.nvmlDeviceGetUtilizationRates(self.gpu_handle).gpu
                except pynvml.NVMLError: self.gpu_available = False
            
            self.data.append({
                "timestamp_sec": current_time, "cpu_percent": cpu_percent, "mem_used_gb": mem_used_gb, 
                "gpu_mem_used_gb": gpu_mem_used_gb, "gpu_utilization_percent": gpu_utilization,
                "disk_read_total_mb": read_mb, "disk_write_total_mb": write_mb,
            })
            time.sleep(self.interval)

def plot_metrics(df, title, output_dir, filename):
    if df.empty: print("\033[93m警告: 未收集到监控数据，跳过图表生成。\033[0m"); return
    print("🎨 正在生成资源消耗图表..."); sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(5, 1, figsize=(14, 20), sharex=True)
    fig.suptitle(title, fontsize=18, y=0.99)
    sns.lineplot(ax=axes[0], x='timestamp_sec', y='cpu_percent', data=df, label='CPU Utilization (%)', color='royalblue')
    axes[0].set_ylabel('CPU (%)')
    sns.lineplot(ax=axes[1], x='timestamp_sec', y='mem_used_gb', data=df, label='Process Memory Usage (GB)', color='forestgreen')
    axes[1].set_ylabel('RAM (GB)')
    sns.lineplot(ax=axes[2], x='timestamp_sec', y='gpu_mem_used_gb', data=df, label='GPU Memory Usage (GB)', color='crimson')
    axes[2].set_ylabel('VRAM (GB)')
    sns.lineplot(ax=axes[3], x='timestamp_sec', y='gpu_utilization_percent', data=df, label='GPU Utilization (%)', color='darkorange')
    axes[3].set_ylabel('GPU Utilization (%)')
    axes[4].plot(df['timestamp_sec'], df['disk_read_total_mb'], label='Cumulative Disk Read (MB)', color='mediumpurple')
    axes[4].plot(df['timestamp_sec'], df['disk_write_total_mb'], label='Cumulative Disk Write (MB)', color='gold', linestyle='--')
    axes[4].set_ylabel('Disk I/O (MB)')
    axes[4].set_xlabel('Time (seconds)')
    for ax in axes: ax.legend(); ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout(rect=[0, 0, 1, 0.97]); filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath); plt.close(); print(f"📊 图表已保存至: {filepath}")


class ModelContext:
    """一个容器类，用于存储加载好的模型、数据集和配置参数。"""
    def __init__(self):
        self.model = None
        self.dataset_keys = []
        self.args = None
        # LLM专用，用于在预处理中访问数据
        self.llm_video_time_index = {}

def load_llm_model_weights(args, model, model_dir):
    """专门为LLM Pipeline加载权重的辅助函数"""
    if args.rank != -1:
        model.plm.load_adapter(model_dir, adapter_name='default')
        model.modules_except_plm.load_state_dict(torch.load(os.path.join(model_dir, 'modules_except_plm.bin')))
    else:
        model.load_state_dict(torch.load(os.path.join(model_dir, 'model.bin')))
    return model

def setup_context(args, context):
    """
    根据命令行参数 `--model-type`，加载并初始化相应的模型和数据。
    """
    context.args = args
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)

    if args.model_type == 'llm':
        # --- LLM 加载逻辑 ---
        if not LLM_AVAILABLE: raise ImportError("请求测试LLM，但相关模块未找到。")
        print("正在加载LLM模型及数据...")
        
        plm, _, _ = load_plm(args.plm_type, args.plm_path, device_input_side=args.device)
        if args.rank != -1: plm = peft_model(plm, args.plm_type, args.rank)
        out_dim = 1 if args.loss_func == 'bce' else 2
        networking_head = NetworkingHead(input_dim=plm.hidden_size, out_dim=out_dim, fut_window=args.fut_window).to(args.device)
        plm.set_networking_head(networking_head)
        embed_size_map = {'gpt2': 1024, 'llama': 4096, 'mistral': 4096}
        embed_size = embed_size_map.get(args.plm_type, 4096)
        pipeline_instance = Pipeline(plm, loss_func=args.loss_func, fut_window=args.fut_window, device=args.device, embed_size=embed_size, using_multimodal=False).to(args.device)
        torch.set_float32_matmul_precision('high')

        if os.path.exists(args.llm_model_path):
            context.model = load_llm_model_weights(args, pipeline_instance, args.llm_model_path)
            print(f'✅ 成功加载LLM模型权重: {args.llm_model_path}')
        else:
            print(f'\033[91m错误: LLM模型路径 {args.llm_model_path} 未找到。\033[0m'); exit(1)
        context.model.eval()

        csv_path = os.path.join(cfg.dataset_dir, cfg.dataset_name)
        feature_keys = ["pixels", "areas", "edges", "corner", "hist", "hog", "sift", "l2"]
        try:
            with open(csv_path, 'r', newline='') as f:
                reader = csv.DictReader(f, delimiter=',')
                for row in reader:
                    key = (row["video name"], int(row["time"]), int(row["height"]), int(row["fps"]))
                    parsed_sample = {"height": float(row["height"]), "fps": float(row["fps"])}
                    for k in feature_keys:
                        try: parsed_sample[k] = ast.literal_eval(row[k])
                        except (ValueError, SyntaxError): parsed_sample[k] = []
                    context.llm_video_time_index[key] = parsed_sample
            if not context.llm_video_time_index: raise FileNotFoundError(f"文件为空或格式错误: {csv_path}")
            context.dataset_keys = list(context.llm_video_time_index.keys())
            print("✅ LLM模型及数据加载完成。")
        except FileNotFoundError as e:
            print(f"\033[91m错误: LLM数据集CSV加载失败: {e}\033[0m"); exit(1)

    elif args.model_type == 'rl':
        # --- RL 加载逻辑 ---
        print("正在加载RL小模型及数据...")
        input_size = 7; hidden_size = 32; output_size = 1 # 根据 rl_preference_model.py 的定义
        context.model = SimpleClassifier(input_size, hidden_size, output_size).to(args.device)
        
        if os.path.exists(args.rl_model_path):
            context.model.load_state_dict(torch.load(args.rl_model_path, map_location=args.device))
            print(f'✅ 成功加载RL模型权重: {args.rl_model_path}')
        else:
            print(f'\033[91m错误: RL模型路径 {args.rl_model_path} 未找到。\033[0m'); exit(1)
        context.model.eval()
        
        video_names = ['BigBuckBunny']
        heights = [360, 540, 720]
        fps_list = [20, 25, 30]
        for v in video_names:
            for h in heights:
                for f in fps_list:
                    for i in range(300): # 假设视频有300帧
                        context.dataset_keys.append((v, h, f, i))
        print("✅ RL模型及模拟数据加载完成。")

def llm_preprocess_single(sample_key, context):
    """LLM的单样本预处理逻辑"""
    args = context.args
    feature_keys = ["pixels", "areas", "edges", "corner", "hist", "hog", "sift", "l2"]
    feature_sequence = []
    for offset in reversed(range(args.his_window)):
        tt = (sample_key[1] - offset) % args.video_len
        key = (sample_key[0], tt, sample_key[2], sample_key[3])
        past_sample = context.llm_video_time_index.get(key)
        if not past_sample: raise ValueError(f"数据未找到: {key}")
        
        per_frame_features = np.zeros((30, 8), dtype=np.float32)
        for j, k in enumerate(feature_keys):
            feature_list = past_sample.get(k, [])
            num_frames = min(30, len(feature_list))
            if num_frames > 0: per_frame_features[:num_frames, j] = feature_list[:num_frames]
        
        flat_features = per_frame_features.flatten().tolist()
        feature_vector = flat_features + [past_sample["height"], past_sample["fps"]]
        feature_sequence.append(feature_vector)
    
    video_info = (sample_key[0], sample_key[2], sample_key[3], sample_key[1])
    return feature_sequence, video_info

def llm_batch_inference_task(sample_keys, context):
    """LLM的混合并行批处理任务"""
    args = context.args
    batch_history_list = []
    batch_video_info = []

    with concurrent.futures.ThreadPoolExecutor() as executor:
        future_to_key = {executor.submit(llm_preprocess_single, key, context): key for key in sample_keys}
        for future in concurrent.futures.as_completed(future_to_key):
            try:
                feature_sequence, video_info = future.result()
                batch_history_list.append(feature_sequence)
                batch_video_info.append(video_info)
            except Exception as e:
                print(f"样本 {future_to_key[future]} 预处理失败: {e}")

    if not batch_history_list: return 0

    history_tensor = torch.tensor(batch_history_list, dtype=torch.float32).to(args.device)
    dummy_future = torch.zeros((len(batch_history_list), args.fut_window), dtype=torch.long).to(args.device)

    with torch.no_grad():
        _ = context.model.inference(history_tensor, dummy_future, batch_video_info)
        
    return len(batch_history_list)

def rl_preprocess_single(sample_key, args):
    """RL的单样本预处理逻辑"""
    video_name, height, fps, index = sample_key
    features = get_feature_no_ffmpeg(video_name, height, fps, index, args.rl_frame_path)
    input_vec = list(features) + [height, fps]
    return torch.tensor(input_vec, dtype=torch.float32)

def rl_batch_inference_task(sample_keys, context):
    """RL小模型的混合并行批处理任务"""
    args = context.args
    feature_tensors = []
    
    with concurrent.futures.ThreadPoolExecutor() as executor:
        future_to_key = {executor.submit(rl_preprocess_single, key, args): key for key in sample_keys}
        for future in concurrent.futures.as_completed(future_to_key):
            try:
                feature_tensors.append(future.result())
            except Exception as e:
                print(f"样本 {future_to_key[future]} 预处理失败: {e}")

    if not feature_tensors: return 0

    batch_tensor = torch.stack(feature_tensors).to(args.device)

    with torch.no_grad():
        _ = context.model(batch_tensor)
        
    return len(feature_tensors)


def run_single_batch_test(args, model_context):
    """执行一次批处理测试"""
    batch_keys = [random.choice(model_context.dataset_keys) for _ in range(args.batch_size)]

    monitor = ResourceMonitor(interval=args.monitor_interval)
    monitor.start()

    start_time = time.time()
    
    if args.model_type == 'llm':
        success_count = llm_batch_inference_task(batch_keys, model_context)
    elif args.model_type == 'rl':
        success_count = rl_batch_inference_task(batch_keys, model_context)
    else:
        success_count = 0
    
    end_time = time.time()
    
    resource_df = monitor.stop()
    
    total_time = end_time - start_time
    return total_time, success_count, resource_df

def run_benchmark(args):
    """执行性能测试的主函数"""
    context = ModelContext()
    setup_context(args, context)
    
    if not context.dataset_keys:
        print("\033[91m错误: 数据集为空，无法开始测试！\033[0m"); return

    all_run_stats, all_run_dfs = [], []

    for i in range(args.runs):
        print(f"\n===== [ 第 {i + 1}/{args.runs} 轮测试 ] =====")
        total_time, success, df = run_single_batch_test(args, context)
        
        throughput = success / total_time if total_time > 0 else 0
        avg_latency_per_sample = (total_time / success * 1000) if success > 0 else 0
        
        print(f"轮次 {i+1} 结果: 总耗时={total_time:.4f}s, 吞吐量={throughput:.2f} 样本/秒, 单样本平均延迟={avg_latency_per_sample:.2f}ms")
        all_run_stats.append({'throughput': throughput, 'avg_latency': avg_latency_per_sample, 'total_time': total_time})
        all_run_dfs.append(df)

    # --- 报告最终结果 ---
    output_dir = 'benchmark'
    os.makedirs(output_dir, exist_ok=True)
    stats_df = pd.DataFrame(all_run_stats)
    avg_stats = stats_df.mean()
    
    filename_suffix = f'{args.model_type}_b{args.batch_size}_r{args.runs}'
    if all_run_dfs:
        combined_df = pd.concat(all_run_dfs, ignore_index=True)
        resource_filename = os.path.join(output_dir, f'resource_metrics_{filename_suffix}.csv')
        combined_df.to_csv(resource_filename, index=False)
        print(f"\n💾 所有轮次的资源监控数据已合并保存至: {resource_filename}")
        plot_title = f'Avg Resource Consumption ({args.model_type.upper()} Batch Size: {args.batch_size}, {args.runs} runs)'
        plot_filename = f'performance_report_{filename_suffix}_avg.png'
        plot_metrics(combined_df, plot_title, output_dir, plot_filename)
        
    report = f"""
    ============================================================
    🚀 {args.model_type.upper()} 批处理性能平均报告 ({args.runs} 轮测试)
    ------------------------------------------------------------
    批处理大小 (Batch Size): {args.batch_size}
    
    平均性能指标:
      - 吞吐量:            {avg_stats.get('throughput', 0):.2f} 样本/秒
      - 单样本平均延迟:    {avg_stats.get('avg_latency', 0):.2f} 毫秒
      - 单批次平均耗时:    {avg_stats.get('total_time', 0) * 1000:.2f} 毫秒
    ============================================================
    """
    print(report)
    report_filename = os.path.join(output_dir, f'performance_summary_{filename_suffix}.txt')
    with open(report_filename, 'w', encoding='utf-8') as f: f.write(report.strip())
    print(f"📋 最终性能摘要已保存至: {report_filename}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='通用批处理性能测试脚本 (支持LLM和RL)', formatter_class=argparse.RawTextHelpFormatter)
    
    # --- 核心测试参数 ---
    parser.add_argument('--model-type', type=str, required=True, choices=['llm', 'rl'], help='要测试的模型类型: "llm" 或 "rl"')
    parser.add_argument('--batch-size', type=int, required=True, help='每个批次处理的样本数量')
    parser.add_argument('--runs', type=int, default=3, help='测试执行的轮次，用于计算平均值')
    parser.add_argument('--monitor-interval', type=float, default=0.1, help='资源监控的采样间隔（秒）')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='运行模型的设备: "cuda" 或 "cpu"')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')

    # --- LLM 相关参数 ---
    llm_group = parser.add_argument_group('LLM Parameters')
    llm_group.add_argument('--llm-model-path', type=str, help='(LLM) 已训练模型的权重目录路径')
    llm_group.add_argument('--plm-path', type=str, help='(LLM) 预训练语言模型（PLM）的根目录')
    llm_group.add_argument('--plm-type', type=str, default='t5-lm', help='(LLM) 预训练模型的类型')
    llm_group.add_argument('--rank', type=int, default=-1, help='(LLM) LoRA 的秩 (rank)，-1表示不使用LoRA')
    llm_group.add_argument('--his-window', type=int, default=3, help='(LLM) 历史特征窗口大小')
    llm_group.add_argument('--fut-window', type=int, default=3, help='(LLM) 未来预测窗口大小')
    llm_group.add_argument('--video-len', type=int, default=10, help='(LLM) 视频特征序列的长度')
    llm_group.add_argument('--loss-func', type=str, default='bce', help='(LLM) 模型的损失函数类型')

    # --- RL 相关参数 ---
    rl_group = parser.add_argument_group('RL Parameters')
    rl_group.add_argument('--rl-model-path', type=str, help='(RL) SimpleClassifier模型的权重路径 (.pth)')
    rl_group.add_argument('--rl-frame-path', type=str, help='(RL) 预先提取的视频帧图片根目录')

    args = parser.parse_args()
    
    # 根据模型类型检查所需参数是否提供
    if args.model_type == 'llm' and not args.llm_model_path:
        parser.error("--model-type 'llm' requires --llm-model-path")
    if args.model_type == 'rl' and (not args.rl_model_path or not args.rl_frame_path):
        parser.error("--model-type 'rl' requires --rl-model-path and --rl-frame-path")

    run_benchmark(args)

