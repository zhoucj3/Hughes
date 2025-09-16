import get_feature_label
import os
import csv
import random

time_list = [i for i in range(10)]
width_list = [1280, 960, 854, 640]
height_list = [720, 540, 480, 360]
fps_list = [30, 25, 20, 15]
directory_path = './video'
items = os.listdir(directory_path)

csv_file_path = "./dataset/total.csv"
# 写入 CSV 文件
with open(csv_file_path, mode='a', newline='') as file:
    writer = csv.writer(file)
    new_row = ['pixel diff', 'area diff', 'edge diff', 'hist diff', 'surf diff', 'height', 'fps', 'label']
    # 写入新行
    writer.writerow(new_row)
file.close()

pixel_diff = []
area_diff = []
edge_diff = []
hist_diff = []
surf_diff = []
height_in = []
fps_in = []
label_list = []
for item in items:
    video_name = item
    for t in time_list:
        for height in height_list:
                for fps in fps_list:
                    # 获取图像差异五元组 
                    pixel, area, edge, hist, surf = get_feature_label.get_feature(video_name, height, fps, t * fps)
                    pixel_diff.append(pixel)
                    area_diff.append(area)
                    edge_diff.append(edge)
                    hist_diff.append(hist)
                    surf_diff.append(surf)
                    height_in.append(height)
                    fps_in.append(fps)
                    # 获得标签
                    label = get_feature_label.get_label(video_name, height, fps, t)
                    label_list.append(label)
index_list = [i for i in range(len(pixel_diff))]
random.shuffle(index_list)

# 将数据写入csv
with open(csv_file_path, mode='a', newline='') as file:
    writer = csv.writer(file)
    for i in index_list:
        # 写入新行
        new_row = []
        new_row.append(pixel_diff[i])
        new_row.append(area_diff[i])
        new_row.append(edge_diff[i])
        new_row.append(hist_diff[i])
        new_row.append(surf_diff[i])
        new_row.append(height_in[i])
        new_row.append(fps_in[i])
        new_row.append(label_list[i])
        writer.writerow(new_row)
file.close()