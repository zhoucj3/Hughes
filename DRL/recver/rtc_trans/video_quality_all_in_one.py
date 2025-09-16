import time
import os
import sys
time_start = time.time()
# 检查是否有足够的参数传递给脚本
# if len(sys.argv) < 3:
#     print("缺少参数")
#     sys.exit(1)

# src_name = 'BigBuckBunny'
src_name = 'CSGO'
# src_name = 'RoastDuck'

env_name = '5g'
# env_name = '5g'

algorithm_name = 'hughes_llm'

path = os.path.join('/home/zcj/package/WebRTC/yuqian/yec/rtc_trans/results/', src_name, env_name, algorithm_name)
os.makedirs(path, exist_ok=True)
path = path + '/'

src_path = '/home/zcj/package/WebRTC/yuqian/yec/source_video/' + src_name + '/ref.rgb'

os.system('rm -rf ' + str(path) + '*')

# 获取命令行参数
quality_name = 'psnr'
os.system('cp -r /mnt/hgfs/share/data/* ' + str(path))
os.system('cp -r /home/zcj/package/WebRTC/yuqian/yec/video/* ' + str(path))
# 计算psnr
os.system('rm -f ' + str(path) + '*.webm')
os.system('rm -f ' + str(path) + '*.yuv')
os.system('rm -f ' + str(path) + '*.rgb')
# 调用trans生成webm
os.system('./trans ' + path + ' ' + str(30))
# 对齐，生成gop.txt
os.system('python3 src_dst_detla.py ' + path)

gop = []
with open (path + 'gop.txt', 'r') as file:
    lines = file.readlines()
file.close()

for line in lines:
    if (line.startswith('gop')):
        temp = line.split('width=')[-1]
        width = int(temp.split(',')[0])
        height = int(line.split('height=')[-1])
        gop.append([width, height])

for i in range(1, len(gop) + 1):
    # 生成yuv
    command = 'vpxdec '+ str(path)+'vp8_gop' + str(i) +'.webm --rawvideo -o ' +str(path) +'gop' + str(i) + '.yuv'
    os.system(command)
    os.system('rm ' + str(path) + 'vp8_gop'+ str(i) +'.webm')
    # 生成rgb
    command = 'ffmpeg -y -s ' + str(gop[i-1][0]) + 'x' + str(gop[i-1][1]) + \
         ' -i '+str(path)+'gop'+ str(i)+'.yuv -vf "format=rgb24" '+ str(path) +'gop' + str(i)+'.rgb'
    os.system(command)
    os.system('rm ' + str(path) + '*.yuv')
    os.system('python3 cal_video_quality.py ' + str(i) + ' '+ str(src_path) + ' ' + str(path) + ' psnr')
    os.system('rm ' + str(path) + '*.rgb')
time_end = time.time()
print(time_start)
print(time_end)
print(time_end - time_start)