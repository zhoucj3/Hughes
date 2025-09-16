import os
import subprocess

# --- 配置 ---
# 视频源文件的根目录
INPUT_ROOT_DIR = '/home/zcj/package/WebRTC/yec/Desktop/RFABR/video_feature/video'
# 输出图片帧的根目录
OUTPUT_ROOT_DIR = '/home/zcj/package/WebRTC/yec/Desktop/RFABR/out_frame'

def convert_videos_to_frames(input_dir, output_dir):
    """
    遍历输入目录中的视频，将其转换为PNG帧并存放到输出目录。
    """
    print(f"🚀 开始处理视频...")
    print(f"源目录: {input_dir}")
    print(f"输出目录: {output_dir}")

    # 遍历每个视频名称的文件夹 (例如 BigBuckBunny, Cheetah)
    for video_name in os.listdir(input_dir):
        video_source_path = os.path.join(input_dir, video_name)

        # 确保它是一个目录
        if not os.path.isdir(video_source_path):
            continue

        print(f"\n📁 正在处理视频系列: {video_name}")

        # 遍历目录中的每个webm文件 (例如 180.webm, 360.webm)
        for filename in os.listdir(video_source_path):
            if filename.endswith('.webm'):
                # 分离文件名和扩展名以获取分辨率 (例如 '180')
                resolution = os.path.splitext(filename)[0]
                input_file_path = os.path.join(video_source_path, filename)

                # 构建输出目录路径 (例如 .../out_frame/BigBuckBunny/180P)
                output_subdir_name = f"{resolution}P"
                output_path = os.path.join(output_dir, video_name, output_subdir_name)

                # 如果输出目录不存在，则创建它
                os.makedirs(output_path, exist_ok=True)

                # 构建输出文件的命名格式 (例如 .../180P/frame_%03d.png)
                # 使用 %03d 可以确保数字不足3位时前面补0，例如 frame_001.png
                output_file_pattern = os.path.join(output_path, 'frame_%03d.png')

                # 构建并执行ffmpeg命令
                command = [
                    'ffmpeg',
                    '-i', input_file_path,
                    '-vsync', '0',
                    output_file_pattern
                ]

                print(f"  - 正在转换: {filename} -> {output_subdir_name}/")
                try:
                    # 执行命令，隐藏ffmpeg的输出以保持界面清洁
                    # 如果想看到ffmpeg的详细输出，可以去掉 stdout 和 stderr 参数
                    # subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    subprocess.run(command, check=True)
                    print(f"  ✔︎ 转换成功: {filename}")
                except subprocess.CalledProcessError as e:
                    print(f"  ❌ 转换失败: {filename}")
                    print(f"  错误信息: {e.stderr.decode()}")
                except FileNotFoundError:
                    print("❌ 错误: 'ffmpeg' 命令未找到。请确保 ffmpeg 已安装并在系统的 PATH 中。")
                    return # 如果ffmpeg未安装，则直接退出

    print("\n🎉 所有视频处理完成！")

if __name__ == '__main__':
    convert_videos_to_frames(INPUT_ROOT_DIR, OUTPUT_ROOT_DIR)