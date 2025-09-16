import csv
import numpy as np
import os
import matplotlib.pyplot as plt
path = './emulated-dataset/5g_trace/all'
file_list = os.listdir(path)
for file in file_list:
    bwlist = []
    rttlist = []
    file_path  = path + '/' + file
    print(file)
    with open(file_path, newline='') as csvfile:
    # 创建CSV读取器
        reader = csv.reader(csvfile)
        # 遍历每一行
        for row in reader:
            if row[-1] == 'Rtt':
                continue
            else:
                bwlist.append(float(row[-2]))
                rttlist.append(float(row[-1]))
    print('bw average:' , np.mean(bwlist))
    print('rtt average:', np.mean(rttlist))
    xlist = [i + 1 for i in range(len(bwlist))]
    plt.plot(xlist, bwlist)
    plt.show()