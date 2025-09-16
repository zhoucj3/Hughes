import cv2
import numpy as np
import sys

def cal_psnr_myself(frame_src, frame_dst):
    mse = np.mean((frame_src - frame_dst) ** 2)
    if mse < 1e-5:
        psnr = float('100.00')
    else:
        max_pixel_value = 255  # 假设像素值范围为0到255
        psnr = 10 * np.log10((max_pixel_value ** 2) / mse)
    return psnr

def cal_psnr_cv(frame_src, frame_dst):
    return cv2.PSNR(frame_src, frame_dst)

def cal_ssim(frame_src, frame_dst):
    return cv2.SSIM(frame_src, frame_dst)


# 检查是否有足够的参数传递给脚本
if len(sys.argv) < 5:
    print("Usage: python script.py <string_parameter>")
    sys.exit(1)  # 退出并返回错误代码

# 获取命令行参数
gop_num = int(sys.argv[1])
src_path = sys.argv[2]
dst_path = sys.argv[3]
video_qulity = sys.argv[4]


file_src = src_path
file_dst = dst_path + "gop" + str(gop_num) + ".rgb"
index_file = dst_path + "gop.txt"

index_list = []
width = 0
height = 0
with open(index_file) as file:
    contents = file.read()
lines = contents.split("\n")
falg = 0
for line in lines:
    if line == '':
        continue
    if line.startswith("gop" + str(gop_num)):
        width = int(line.split("=")[1].split(",")[0])
        height = int(line.split("height=")[1])
        falg = 1
    elif line.startswith("gop" + str(gop_num + 1)):
        falg = 0
        break
    elif falg == 1:
        index_list.append(int(line))
file.close()

src_length = 1920 * 1080 * 3
dst_length = width * height * 3
f_src = open(file_src, 'rb')
f_dst = open(file_dst, 'rb')
if gop_num == 1:
    f_quality = open(dst_path + str(video_qulity) +  ".txt", 'w')
else:
    f_quality = open(dst_path + str(video_qulity) +".txt", 'a')
total_quality = 0
for i in range(len(index_list)):
    offset_src = 1920 * 1080 * 3 * (index_list[i] % 300)
    f_src.seek(offset_src, 0)
    frame_src = np.fromfile(f_src, dtype=np.uint8, count=src_length)
    frame_src = frame_src.astype(np.float32)
    frame_src = frame_src.reshape(1080, 1920, 3)
    # webrtc输入端是bgr，导致输入端r和b颠倒，所以添加下面一行
    # 这里是接收方转换颜色空间，下面一行用于bgr转换为rgb
    # frame_src = frame_src[:, :, ::-1]
    # 测试，观察帧是否对应的上
    if i == 0:
        cv2.imwrite(str(i) + "src.jpeg", frame_src)
    offset_dst = width * height * 3 * i
    f_dst.seek(offset_dst, 0)
    frame_dst = np.fromfile(f_dst, dtype=np.uint8, count=dst_length)
    frame_dst = frame_dst.astype(np.float32)
    frame_dst = frame_dst.reshape(height, width, 3)
    # webrtc输入端是rgb，导致播放端r和b颠倒，所以添加下面一行
    # 这里是接收方转换颜色空间，下面一行用于bgr转换为rgb
    frame_dst = frame_dst[:, :, ::-1]
    # 测试，观察帧是否对应的上
    if i == 0:
        cv2.imwrite(str(i) + "dst.jpeg", frame_dst)
    # 插值
    frame_dst = cv2.resize(frame_dst, (frame_src.shape[1], frame_src.shape[0]), interpolation=cv2.INTER_LINEAR)
    qulaity = 0
    if video_qulity == 'psnr':
        qulaity = cal_psnr_cv(frame_src, frame_dst)
    total_quality += qulaity
    f_quality.write("index=" + str(index_list[i]) + ",psnr=" + str(qulaity) + "\n")

f_quality.write("frame number is " + str(len(index_list)) + '\n')
f_quality.write("gop" + str(gop_num) + " average psnr=" + str(total_quality/len(index_list)) + '\n')
print("frame number is " + str(len(index_list)))
print("gop" + str(gop_num) + " average psnr=" + str(total_quality/len(index_list)))

f_src.close()
f_dst.close()
f_quality.close()