import os
import pandas as pd
import csv
# 获取视频文件夹名称
directory_path = './video'
items = os.listdir(directory_path)
time_list = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
def find_ones(csv_file):
    count = 0
    total = 0
    with open(csv_file, 'r') as file:
        reader = csv.reader(file)
        rows = list(reader)
    # 获取列名
    header = rows[0]
    # 遍历每一行和列，找到值为1的位置
    for i, row in enumerate(rows[1:], start=1):  # 从第二行开始遍历，第一行是列名
        for j, value in enumerate(row):
            if (value[-1] == 'P'):
                continue
            if float(value) < 0:
                count += 1
            total += 1
    return count, total

total_all = 0
count_all = 0
for item in items:
    for t in time_list:
        print('./dataset/' + item + '/' +  str(t) + '.csv')
        c1, t1 = find_ones('./dataset/' + item + '/' +  str(t) + '.csv')
        total_all += t1
        count_all += c1
print(count_all / total_all)