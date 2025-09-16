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
import queue


import numpy as np
import torch
import pandas as pd


import psutil
import pynvml


import matplotlib.pyplot as plt
import seaborn as sns


from models.networking_head import NetworkingHead
from models.low_rank import peft_model
from models.pipeline import Pipeline
from utils.plms_utils import load_plm
from config import cfg



class ResourceMonitor:
    def __init__(self, interval=0.2):
        self.interval = interval
        self._stop_event = threading.Event()
        self.data = []
        self.process = psutil.Process(os.getpid())

        try:
            pynvml.nvmlInit()
            self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.gpu_available = True
        except pynvml.NVMLError:
            print(f"\033[93m警告: NVML 初始化失败，GPU监控将被禁用 (间隔: {self.interval}s)。\033[0m")
            self.gpu_available = False
            
        self.disk_io_start = psutil.disk_io_counters()

    def start(self):
        self.start_time = time.time()
        self.monitor_thread = threading.Thread(target=self._collect_data, daemon=True)
        self.monitor_thread.start()
        print(f"✅ 资源监控已启动 (间隔: {self.interval}s)...")

    def stop(self):
        self._stop_event.set()
        if hasattr(self, 'monitor_thread'):
            self.monitor_thread.join(timeout=self.interval * 2)
        if self.gpu_available:
            pynvml.nvmlShutdown()
        print("🛑 资源监控已停止。")
        return pd.DataFrame(self.data)

    def _collect_data(self):
        """后台采集数据"""
        while not self._stop_event.is_set():
            current_time = time.time() - self.start_time
            
            with self.process.oneshot():
                cpu_percent = self.process.cpu_percent()
                mem_used_gb = self.process.memory_info().rss / (1024**3)

            disk_io_now = psutil.disk_io_counters()
            read_mb = (disk_io_now.read_bytes - self.disk_io_start.read_bytes) / (1024**2)
            write_mb = (disk_io_now.write_bytes - self.disk_io_start.write_bytes) / (1024**2)

            gpu_mem_used_gb, gpu_utilization = 0, 0
            if self.gpu_available:
                try:
                    gpu_info = pynvml.nvmlDeviceGetMemoryInfo(self.gpu_handle)
                    gpu_mem_used_gb = gpu_info.used / (1024**3)
                    gpu_utilization = pynvml.nvmlDeviceGetUtilizationRates(self.gpu_handle).gpu
                except pynvml.NVMLError:
                    self.gpu_available = False

            self.data.append({
                "timestamp_sec": current_time, "cpu_percent": cpu_percent,
                "mem_used_gb": mem_used_gb, "gpu_mem_used_gb": gpu_mem_used_gb,
                "gpu_utilization_percent": gpu_utilization,
                "disk_read_total_mb": read_mb, "disk_write_total_mb": write_mb,
            })
            time.sleep(self.interval)


def plot_metrics(df, num_requests, output_dir='./benchmark'):
    if df.empty:
        print("\033[93m警告: 未收集到监控数据，跳过图表生成。\033[0m")
        return
    print("🎨 正在生成资源消耗图表...")
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(5, 1, figsize=(14, 20), sharex=True)
    fig.suptitle(f'Resource Consumption for Performance Test ({num_requests} Concurrent Requests)', fontsize=18, y=0.99)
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
    for ax in axes:
        ax.legend()
        ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    filename = os.path.join(output_dir, f'performance_report_{num_requests}_requests.png')
    plt.savefig(filename)
    plt.close()
    print(f"📊 图表已保存至: {filename}")


class ModelContext:
    def __init__(self):
        self.pipeline = None
        self.video_time_index = {}
        self.args = None
        self.feature_keys = ["pixels", "areas", "edges", "corner", "hist", "hog", "sift", "l2"]
        self.inference_lock = threading.Lock()

def load_model(args, model, model_dir):
    if args.rank != -1:
        model.plm.load_adapter(model_dir, adapter_name='default')
        model.modules_except_plm.load_state_dict(torch.load(os.path.join(model_dir, 'modules_except_plm.bin')))
    else:
        model.load_state_dict(torch.load(os.path.join(model_dir, 'model.bin')))
    return model

def setup_model_and_data(args, context):
    """加载模型和数据，只执行一次"""
    context.args = args
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    print("模型加载中...")
    plm, _, _ = load_plm(args.plm_type, args.plm_path, device_input_side=args.device)
    if args.rank != -1: plm = peft_model(plm, args.plm_type, args.rank)
    out_dim = 1 if args.loss_func == 'bce' else 2
    networking_head = NetworkingHead(input_dim=plm.hidden_size, out_dim=out_dim, fut_window=args.fut_window).to(args.device)
    plm.set_networking_head(networking_head)
    embed_size_map = {'gpt2': 1024, 'llama': 4096, 'mistral': 4096}
    embed_size = embed_size_map.get(args.plm_type, 4096)
    pipeline_instance = Pipeline(plm, loss_func=args.loss_func, fut_window=args.fut_window, device=args.device, embed_size=embed_size, using_multimodal=False).to(args.device)
    torch.set_float32_matmul_precision('high')
    if os.path.exists(args.model_path):
        context.pipeline = load_model(args, pipeline_instance, args.model_path)
        print(f'✅ 成功加载模型权重: {args.model_path}')
    else:
        print(f'\033[91m错误: 模型路径 {args.model_path} 未找到。\033[0m')
        exit(1)
    context.pipeline.eval()
    print("模型已设置为评估模式")
    csv_path = os.path.join(cfg.dataset_dir, cfg.dataset_name)
    print(f"正在从 {csv_path} 预加载并索引数据...")
    try:
        with open(csv_path, 'r', newline='') as f:
            reader = csv.DictReader(f, delimiter=',')
            for row in reader:
                key = (row["video name"], int(row["time"]), int(row["height"]), int(row["fps"]))
                parsed_sample = {"height": float(row["height"]), "fps": float(row["fps"])}
                for k in context.feature_keys:
                    try: parsed_sample[k] = ast.literal_eval(row[k])
                    except (ValueError, SyntaxError): parsed_sample[k] = []
                context.video_time_index[key] = parsed_sample
        if not context.video_time_index: raise FileNotFoundError(f"文件为空或格式错误: {csv_path}")
        print("数据预加载完成。")
    except FileNotFoundError as e:
        print(f"\033[91m错误: 数据集CSV加载失败: {e}\033[0m")
        exit(1)

def local_inference_task(sample_key, context):
    try:
        args = context.args
        feature_sequence = []
        for offset in reversed(range(args.his_window)):
            tt = (sample_key[1] - offset) % args.video_len
            key = (sample_key[0], tt, sample_key[2], sample_key[3])
            past_sample = context.video_time_index.get(key)
            if not past_sample: raise ValueError(f"数据未找到: {key}")
            
            per_frame_features = np.zeros((30, 8), dtype=np.float32)
            for j, k in enumerate(context.feature_keys):
                feature_list = past_sample.get(k, [])
                num_frames = min(30, len(feature_list))
                if num_frames > 0: per_frame_features[:num_frames, j] = feature_list[:num_frames]
            
            flat_features = per_frame_features.flatten().tolist()
            feature_vector = flat_features + [past_sample["height"], past_sample["fps"]]
            feature_sequence.append(feature_vector)
        
        history = torch.tensor([feature_sequence], dtype=torch.float32).to(args.device)
        video_info = (sample_key[0], sample_key[2], sample_key[3], sample_key[1])
        dummy_future = torch.zeros((1, args.fut_window), dtype=torch.long).to(args.device)
        
        # 使用线程锁来确保同一时间只有一个线程在GPU上执行推理
        with context.inference_lock, torch.no_grad():
            pred, _ = context.pipeline.inference(history, dummy_future, video_info)
        
        return "success"
    except Exception:
        return "error"


def run_benchmark(args):
    """执行性能测试的主函数"""
    model_context = ModelContext()
    setup_model_and_data(args, model_context)
    
    all_sample_keys = list(model_context.video_time_index.keys())
    if not all_sample_keys:
        print("\033[91m错误: 没有可用的测试样本数据！\033[0m")
        return

    monitor = ResourceMonitor(interval=args.monitor_interval)
    monitor.start()

    results_queue = queue.Queue()
    stop_event = threading.Event()

    def worker():
        """工作线程，持续执行推理任务直到收到停止信号"""
        while not stop_event.is_set():
            key = random.choice(all_sample_keys)
            start_t = time.time()
            status = local_inference_task(key, model_context)
            latency = time.time() - start_t
            results_queue.put((status, latency))

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_requests) as executor:
        for _ in range(args.num_requests):
            executor.submit(worker)

        print(f"🔥 开始持续压测: 并发={args.num_requests}, 持续时间={args.duration}秒...")
        test_start_time = time.time()
        time.sleep(args.duration)
        stop_event.set()
        test_end_time = time.time()
        
    resource_df = monitor.stop()

    # --- 报告结果 ---
    latencies, success_count, fail_count = [], 0, 0
    while not results_queue.empty():
        status, latency = results_queue.get_nowait()
        if status == 'success':
            success_count += 1
            latencies.append(latency)
        else:
            fail_count += 1
            
    total_time = test_end_time - test_start_time
    rps = success_count / total_time if total_time > 0 else 0
    avg_latency = np.mean(latencies) * 1000 if latencies else 0
    p95_latency = np.percentile(latencies, 95) * 1000 if latencies else 0

    output_dir = 'benchmark'
    os.makedirs(output_dir, exist_ok=True)
    filename_suffix = f'local_c{args.num_requests}_d{args.duration}s'
    resource_data_filename = os.path.join(output_dir, f'resource_metrics_{filename_suffix}.csv')
    try:
        resource_df.to_csv(resource_data_filename, index=False)
        print(f"💾 资源监控数据已保存至: {resource_data_filename}")
    except Exception as e:
        print(f"\033[91m错误: 保存资源数据 CSV 文件失败: {e}\033[0m")
    
    report = f"""
    ============================================================
    🚀 本地推理性能报告 (并发: {args.num_requests}, 持续: {args.duration}s)
    ------------------------------------------------------------
    总耗时:          {total_time:.2f} 秒
    成功请求:        {success_count}
    失败/错误请求:   {fail_count}
    吞吐量 (RPS):    {rps:.2f} 推理/秒
    
    延迟 (Latency):
      - 平均延迟:    {avg_latency:.2f} 毫秒
      - 95分位延迟: {p95_latency:.2f} 毫秒
    ============================================================
    """
    print(report)

    report_filename = os.path.join(output_dir, f'performance_summary_{filename_suffix}.txt')
    with open(report_filename, 'w', encoding='utf-8') as f:
        f.write(report.strip())
    print(f"📋 性能摘要已保存至: {report_filename}")

    plot_metrics(resource_df, args.num_requests, output_dir=output_dir)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='大模型本地并发推理性能测试脚本')
    
    # --- 核心测试参数 ---
    parser.add_argument('--num-requests', type=int, required=True, help='并发水平 (同时运行的推理线程数)')
    parser.add_argument('--duration', type=int, default=30, help='测试持续时间（秒）')
    parser.add_argument('--monitor-interval', type=float, default=0.5, help='资源监控的采样间隔（秒）')
    
    # --- 模型与环境参数 ---
    parser.add_argument('--model-path', type=str, required=True, help='已训练模型的权重目录路径')
    parser.add_argument('--plm-path', type=str, required=True, help='预训练语言模型（PLM）的根目录')
    parser.add_argument('--plm-type', type=str, default='t5-lm', help='预训练模型的类型')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='运行模型的设备')
    parser.add_argument('--rank', type=int, default=-1, help='LoRA 的秩 (rank)，-1表示不使用LoRA')
    parser.add_argument('--his-window', type=int, default=3, help='历史特征窗口大小')
    parser.add_argument('--fut-window', type=int, default=3, help='未来预测窗口大小')
    parser.add_argument('--video-len', type=int, default=10, help='视频特征序列的长度')
    parser.add_argument('--loss-func', type=str, default='bce', help='模型的损失函数类型')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    
    main_args = parser.parse_args()
    run_benchmark(main_args)
