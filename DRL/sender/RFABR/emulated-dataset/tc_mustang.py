import csv
import os
# 使用的数据集存放于mustang_used文件夹
# 5g1 car-1-west.csv
# 5g2 car-2-east.csv
# 4g1 4g-car_0001.csv
# 4g2 4g-train_0001.csv
name = '4g-train_0001.csv'
service = 'SPRINT'
net_interface = 'enx0826ae39e4eb'
falg_5g = False
bw_list = []
rtt_list = []
with open('./emulated-dataset/' + str(name), 'r') as file:
    csv_reader = csv.reader(file)
    for row in csv_reader:
        if (row[-1] == 'Rtt'):
            continue
        else:
            if (row[0] == service or name.startswith('4g')):
                bw_list.append(float(row[-2]))
                rtt_list.append(float(row[-1]))
# 取bwlist最大最小值
bw_list_max = max(bw_list)
bw_list_min = min(bw_list)
bw_high_threshold = 6.0
bw_low_threshold = 0.8
count = 0

for i in range(len(bw_list)):
    bw = bw_list[i]
    # 放缩
    bw = (bw - bw_list_min) * (bw_high_threshold - bw_low_threshold) / \
        (bw_list_max - bw_list_min) + bw_low_threshold
    if falg_5g == True:
        bw /= 8
    bw = round(bw, 4)
    rtt = rtt_list[i]
    loss = 0
    command_str = 'tc qdisc replace dev ' + str(net_interface) + ' root netem rate ' \
        + str(bw) + 'Mbit delay ' + str(rtt) + 'ms ' + 'loss ' + str(loss) + '%'
    os.system(command_str)
    os.system('tc qdisc show dev ' + str(net_interface))
    os.system('sleep 1')
    print(count)
    count += 1
print(111)
os.system('tc qdisc del dev '+ str(net_interface) + ' root')

