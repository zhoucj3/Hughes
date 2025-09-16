import cv2
import numpy as np
import os
from typing import Tuple

# 定义支持的视频文件扩展名
VIDEO_EXTENSIONS = ('.webm', '.mp4', '.avi', '.mov', '.mkv', '.flv')

def calculate_ti_si(video_path: str) -> Tuple[float, float]:
    """
    计算给定视频的时间信息 (TI) 和空间信息 (SI)。

    Args:
        video_path (str): 视频文件的路径。

    Returns:
        Tuple[float, float]: 一个包含 (TI, SI) 的元组。如果视频无法打开，则返回 (0.0, 0.0)。
    """
    if not os.path.exists(video_path):
        print(f"错误: 视频文件未找到 -> {video_path}")
        return 0.0, 0.0

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"错误: 无法打开视频文件 -> {video_path}")
        return 0.0, 0.0

    ti_values = []
    si_values = []
    
    # 读取第一帧作为 n-1 帧
    ret, prev_frame = cap.read()
    if not ret:
        print(f"错误: 无法读取视频的第一帧 -> {video_path}")
        cap.release()
        return 0.0, 0.0

    # 转换为灰度图像    
    prev_frame_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    # --- 初始帧的 SI 计算 ---
    # 对第一帧进行Sobel滤波
    sobel_x = cv2.Sobel(prev_frame_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(prev_frame_gray, cv2.CV_64F, 0, 1, ksize=3)
    # 计算梯度幅值并计算其标准差
    gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    si_values.append(np.std(gradient_magnitude))

    while True:
        ret, current_frame = cap.read()
        if not ret:
            break # 视频结束

        current_frame_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)

        # --- TI 计算 ---
        # 计算 n 与 n-1 帧的帧差
        frame_diff = cv2.absdiff(current_frame_gray, prev_frame_gray)
        # 计算帧差图像的标准差
        ti_values.append(np.std(frame_diff))

        # --- SI 计算 ---
        # 对当前帧进行Sobel滤波
        sobel_x = cv2.Sobel(current_frame_gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(current_frame_gray, cv2.CV_64F, 0, 1, ksize=3)
        # 计算梯度幅值并计算其标准差
        gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        si_values.append(np.std(gradient_magnitude))

        # 更新前一帧
        prev_frame_gray = current_frame_gray

    cap.release()

    # 选取所有帧中的最大值作为最终结果
    final_ti = max(ti_values) if ti_values else 0.0
    final_si = max(si_values) if si_values else 0.0

    return final_ti, final_si

if __name__ == '__main__':
    # ==================================================================
    # --- 用户配置区 ---
    #
    # 1. 指定输入路径：
    #    - 在列表中添加单个视频文件的路径（例如 'video.webm'）。
    #    - 在列表中添加包含视频的目录路径（例如 'my_videos/'）。
    #    - 可以混合添加文件和目录。
    INPUT_PATHS = [
        'video.webm',       # 处理单个文件
        './more_videos/',   # 处理这个目录下的所有视频
        'non_existent_path' # 示例：程序会跳过不存在的路径
    ]

    # 2. 指定输出目录：
    #    - 设置为目录名（例如 'results'），结果将以 .txt 文件形式保存在该目录中。
    #    - 设置为 None，结果将直接打印到控制台。
    OUTPUT_DIRECTORY = 'results'
    # OUTPUT_DIRECTORY = None # 如果想在控制台查看结果，请取消本行注释并注释掉上一行
    # ==================================================================

    # --- 程序主逻辑 ---
    print("--- 初始化，准备处理文件 ---")
    videos_to_process = []
    for path in INPUT_PATHS:
        if not os.path.exists(path):
            print(f"警告: 配置的路径不存在，已跳过 -> {path}")
            continue
        
        if os.path.isfile(path):
            if path.lower().endswith(VIDEO_EXTENSIONS):
                videos_to_process.append(path)
            else:
                print(f"警告: 文件不是支持的视频格式，已跳过 -> {path}")
        elif os.path.isdir(path):
            print(f"正在扫描目录: {path}")
            found_count = 0
            for item in os.listdir(path):
                if item.lower().endswith(VIDEO_EXTENSIONS):
                    videos_to_process.append(os.path.join(path, item))
                    found_count += 1
            print(f"-> 在目录 {path} 中发现 {found_count} 个视频文件。")

    if not videos_to_process:
        print("\n未找到任何可处理的视频文件。程序退出。")
    else:
        print(f"\n--- 总计 {len(videos_to_process)} 个视频待处理，开始执行 ---")
        for video_file in videos_to_process:
            print(f"\n正在分析: {os.path.basename(video_file)}")
            ti, si = calculate_ti_si(video_file)

            if ti < 0: # 跳过处理失败的视频
                continue
            
            # 根据配置决定输出方式
            if OUTPUT_DIRECTORY is None:
                # 打印到控制台
                print(f"✅ 计算完成:")
                print(f"   时间信息 (TI) = {ti:.4f}")
                print(f"   空间信息 (SI) = {si:.4f}")
            else:
                # 输出到文件
                os.makedirs(OUTPUT_DIRECTORY, exist_ok=True) # 确保输出目录存在
                base_name = os.path.basename(video_file)
                file_name_without_ext = os.path.splitext(base_name)[0]
                final_output_file = os.path.join(OUTPUT_DIRECTORY, f"{file_name_without_ext}.txt")
                
                content = f"Video File: {base_name}\n"
                content += f"Temporal Information (TI): {ti:.4f}\n"
                content += f"Spatial Information (SI): {si:.4f}\n"

                try:
                    with open(final_output_file, 'w', encoding='utf-8') as f:
                        f.write(content)
                    print(f"✅ 结果已保存至: {final_output_file}")
                except IOError as e:
                    print(f"❌ 无法写入文件 {final_output_file}: {e}")

        print("\n--- 所有任务已完成 ---")