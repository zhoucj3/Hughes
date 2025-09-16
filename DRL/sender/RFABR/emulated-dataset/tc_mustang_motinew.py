import csv
import numpy as np
import os
def kill_process_by_command(command):
    # 查询包含指定命令的进程
    output = os.popen(f"ps aux | grep '{command}'").read()
    lines = output.strip().split('\n')
    for line in lines:
        # 提取进程 ID
        pid = line.split()[1]
        # 终止进程
        os.system(f"kill {pid}")
        print(f"进程 {command} (PID: {pid}) 已被终止")

# 适用于TOMM 大修版本的new motivation
# 'car-driving-trace-1-TMOBILE-west.csv'
path = './emulated-dataset/5g_trace/all/'
name = 'car-driving-trace-1-TMOBILE-west.csv'
net_interface = 'enx0826ae39e4eb'
bw_list = []
rtt_list = []
with open(path + name, 'r') as file:
    csv_reader = csv.reader(file)
    for row in csv_reader:
        if (row[-1] == 'Rtt'):
            continue
        else:
            bw_list.append(float(row[-2]))
            rtt_list.append(float(row[-1]))
print('bw average:' , np.mean(bw_list))
print('rtt average:', np.mean(rtt_list))
count = 0
for i in range(len(bw_list)):
    bw = bw_list[i]
    bw = round(bw, 4)
    if bw < 0.5:
        bw = 0.5
    rtt = rtt_list[i]
    command_str = 'tc qdisc replace dev ' + str(net_interface) + ' root netem rate ' \
        + str(bw) + 'Mbit delay ' + str(rtt) + 'ms '
    os.system(command_str)
    os.system('tc qdisc show dev ' + str(net_interface))
    os.system('sleep 1')
    print(count)
    count += 1
print('finish')
kill_process_by_command("./peerconnection_client")
os.system('tc qdisc del dev '+ str(net_interface) + ' root')

