import os
import subprocess
import pandas as pd
# 全局变量
# 分辨率档位：720, 540, 480, 360, 180
# 帧率档位：30, 25, 20, 15

width_list = [1280, 960, 854, 640, 320]
height_list = [720, 540, 480, 360, 180]
fps_list = [30, 25, 20, 15, 10]

def run_ffmpeg_command(command):
    try:
        # 使用 subprocess.Popen 运行 ffmpeg 命令
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, shell=True)
        # 读取标准输出和标准错误
        _, error = process.communicate()
        return error
    except Exception as e:
        print(f"function run_ffmpeg_command error: {e}")

def vmaf_main(res_index, fps_index, video_path, time):
    width = width_list[res_index]
    height = height_list[res_index]
    fps = fps_list[fps_index]
    src_video = str(video_path) + '/source.mp4'
    os.system('del *.webm')
    # 取原视频，按照vp8编码器编码视频 为 (resoultion, fps)的视频
    os.system('ffmpeg  -threads 0 -i ' + str(src_video) + ' -ss '+ str(time) +' -t 1 -c:v libvpx -vf \
                scale=' + str(width) + ':' +str(height)\
                    + ' -r ' + str(fps) + ' -c:a libvorbis src.webm')
    fps_count = 1
    res_count = 1
    # 降低帧率得分 >= 降低分辨率得分
    while True:
        if decrease_fps(res_index, fps_index, src_video, time, fps_count) >= \
            decrease_res(res_index, fps_index, src_video, time, res_count):
                # 降低分辨率过多，进入该分支，及时退出
                if res_count > 1:
                    break
                fps_count += 1
        else:
            # 降低帧率过多，进入该分支，及时退出
            if fps_count > 1:
                break
            res_count += 1
    return fps_count , res_count



def decrease_fps(res_index, fps_index, src_video, time, count):
    os.system('del lowfps.webm')
    os.system('del dst.webm')
    # 不能越界
    if (fps_index + count >= len(fps_list)):
        return -1
    width = width_list[res_index]
    height = height_list[res_index]
    fps = fps_list[fps_index]
    # 取原视频，按照vp8编码器编码视频 降低fps档位
    lowfps = fps_list[fps_index + count]
    os.system('ffmpeg -threads 0 -i ' + str(src_video) + ' -ss '+ str(time) +' -t 1 -c:v libvpx -vf \
                scale=' + str(width) + ':' +str(height)\
                    +' -c:a libvorbis -r '+str(lowfps) + ' lowfps.webm')
    # 对low fps视频使用dup进行插帧
    os.system('ffmpeg -threads 0 -i lowfps.webm -filter:v \
            \"minterpolate=\'mi_mode=blend:fps='+str(fps)+'\'\" dst.webm')
    # 计算vmaf
    cal_command = 'ffmpeg -threads 0 -i dst.webm -i src.webm -lavfi libvmaf="model_path=./vmaf_v0.6.1.json" -f null -'
    output = run_ffmpeg_command(cal_command)
    score1 = float(output.split('VMAF score: ')[-1])
    return score1

def decrease_res(res_index, fps_index, src_video, time, count):
    os.system('del lowres.webm')
    os.system('del dst.webm')
    # 不能越界
    if (res_index + count >= len(height_list)):
        return -1
    width = width_list[res_index]
    height = height_list[res_index]
    fps = fps_list[fps_index]
    low_width = width_list[res_index + count]
    low_height = height_list[res_index + count]
    # 取原视频，按照vp8编码器编码视频 降低resolution档位
    os.system('ffmpeg -threads 0 -i ' + str(src_video) + ' -ss '+ str(time) +' -t 1 -c:v libvpx -vf \
                scale=' + str(low_width) + ':' +str(low_height)\
                    +' -c:a libvorbis -r '+str(fps) + ' lowres.webm')
    # 对low res视频使用
    os.system('ffmpeg -threads 0 -i lowres.webm  -vf "scale=' + str(width) + ':' +str(height)\
            + ':flags=bicubic" -c:a copy dst.webm')
    # 计算vmaf
    cal_command = 'ffmpeg -threads 0 -i dst.webm -i src.webm -lavfi libvmaf="model_path=./vmaf_v0.6.1.json" -f null -'
    output = run_ffmpeg_command(cal_command)
    score2 = float(output.split('VMAF score: ')[-1])
    return score2


# 获取目录下所有子目录的名字
directory_path = './video'
items = os.listdir(directory_path)
time = list(range(10))

# 遍历视频类型
for item in items:
    # 遍历时间 or 遍历gop，以1s为单位
    for t in time:
        # 遍历输入的分辨率设置
        for res_index in range(0, len(height_list) - 1):
            # 遍历输入的fps设置
            for fps_index in range(0, len(fps_list) - 1):
                fps_count, res_count = vmaf_main(res_index, fps_index, './video/' + str(item) , t)
                # 写入csv
                csv_file_path = "./dataset/" + str(item) + str('/') + str(t) + ".csv"
                df = pd.read_csv(csv_file_path, index_col=0)
                value = 0
                # 分辨率重要，重要程度为fps_counter
                if fps_count > res_count:
                    value = fps_count
                    df.at[str(height_list[res_index]) + 'P',str(fps_list[fps_index]) + 'fps'] = value
                # 帧率重要，重要程度为res_counter
                else:
                    value = -res_count
                    df.at[str(height_list[res_index]) + 'P',str(fps_list[fps_index]) + 'fps'] = value
                # 将修改后的 DataFrame 写回 CSV 文件
                df.to_csv(csv_file_path)
                print(str(height_list[res_index]) + 'P' + str(fps_list[fps_index]) + 'fps = ', value)