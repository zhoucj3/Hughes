import matplotlib.pyplot as plt
import csv
import os
path = '/home/zcj/package/WebRTC/yec/Desktop/RFABR/emulated-dataset/4g-rtt-for-4gdataset'

f=open(str(path) + '/rtt.txt')

y1=[]
x1=[]
rtt = []
start=0
count = 1
for line in f.readlines():
    yy=line.split( )[-1]
    tt=line.split(':')[1]
    tt=float(tt.split(' ')[0])
    tt=round(tt/1000,3)
    if int(yy)!=0:
        if start==0:
            x1.append(count)
            start=int(tt)
            continue
        if int(yy) > 300:
            continue
        if tt - start < count:
            rtt.append(int(yy))
        else:
            y1.append(int(sum(rtt)/ len(rtt)))
            rtt = []
            count += 1
            x1.append(count)
            rtt.append(int(yy))
y1.append(int(sum(rtt)/ len(rtt)))
f.close()

# plt.plot(x1,y1,linewidth=1)
# plt.xlabel('time/s',fontsize=15)
# plt.ylabel('rtt/ms',fontsize=15)
# plt.legend(fontsize = 10,loc='upper right')
# plt.savefig(str(path) +'/rtt.jpg', bbox_inches='tight')
# plt.show()
rtt_list = y1[:120]
bw_list = []
# 得到bandwidth数据
directory_path = './emulated-dataset/logs_all'
items = os.listdir(directory_path)
for name in items:
    bw_list = []
    name = name.split('.')[0]
    f = open('./emulated-dataset/logs_all/' + str(name) + '.log')
    for line in f.readlines():
        line = line.split(" ")
        bytes = float(line[4])
        ms = float(line[-1].split('\n')[0])
        bw_mbps = bytes * 8 / (ms / 1000) / 1000 / 1000
        bw_list.append(bw_mbps)
        if (len(bw_list) == len(rtt_list)):
            break
    f.close()

    with open("./emulated-dataset/4g_trace/all/"+ str(name) + ".csv", "w", newline="") as file:
        # 创建CSV写入器
        csv_writer = csv.writer(file)
        csv_writer.writerow(['Bandwidth', 'Rtt'])
        for bw, rtt in zip(bw_list, rtt_list):
            csv_writer.writerow([bw, rtt])
    file.close()