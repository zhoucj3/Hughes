import os
width_list = [1280, 960, 854, 640, 320]
height_list = [720, 540, 480, 360, 180]
fps_list = [30, 25, 20, 15, 10]

# 获取目录下所有子目录的名字
directory_path = './video'
items = os.listdir(directory_path)

for item in items:
    print(item)
    src_video = directory_path + '/' + item + '/source.mp4' 
    for i in range(0, len(height_list)):
        for j in range(0, len(fps_list)):
            out_video = directory_path + '/' + item + '/' \
                + str(height_list[i]) + 'P' + str(fps_list[j]) + '.webm'
            command = 'ffmpeg -i ' + str(src_video) + '  -c:v libvpx -vf scale=' + str(width_list[i]) + ':' + str(height_list[i])  \
                        + ' -r ' + str(fps_list[j]) + ' -c:a libvorbis ' + out_video
            # 取原视频，按照vp8编码器编码视频 为 (resoultion, fps)的视频
            os.system(command)
