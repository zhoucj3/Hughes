import csv
import os
# 带宽
BW = {'SPRINT': [], 'TMOBILE': [], 'VERIZON': []}
# RTT
RTT = {
    'SPRINT_EAST' : [],
    'SPRINT_WEST':[],
    'TMOBILE_EAST' :[],
    'TMOBILE_WEST' :[],
    'VERIZON_EAST' :[],
    'VERIZON_WEST' :[]
    }
directory_path = './emulated-dataset/5Gophers-v1.0/All-Carriers/03-User-Mobility'
items = os.listdir(directory_path)
for item in items:
    if item == 'walking-trace.csv':
        continue
    # 打开CSV文件，获取带宽数据
    with open(directory_path + '/' + item, 'r') as file:
        csv_reader = csv.reader(file)
        for row in csv_reader:
            if row[0] != 'TCP':
                continue
            else:
                BW['SPRINT'].append(float(row[3]))
                BW['TMOBILE'].append(float(row[4]))
                BW['VERIZON'].append(float(row[5]))
    file.close()

    # 打开CSV文件，获取RTT数据
    with open("./emulated-dataset/5Gophers-v1.0/All-Carriers/02-Round-Trip-Times/data.csv", 'r') as file:
        csv_reader = csv.reader(file)
        for row in csv_reader:
            if (row[1] == 'SPRINT'):
                if (row[2] == 'US-East'):
                    RTT['SPRINT_EAST'].append(row[0])
                else:
                    RTT['SPRINT_WEST'].append(row[0])
            if (row[1] == 'TMOBILE'):
                if (row[2] == 'US-East'):
                    RTT['TMOBILE_EAST'].append(row[0])
                else:
                    RTT['TMOBILE_WEST'].append(row[0])
            if (row[1] == 'VERIZON'):
                if (row[2] == 'US-East'):
                    RTT['VERIZON_EAST'].append(row[0])
                else:
                    RTT['VERIZON_WEST'].append(row[0])
    file.close()
    service_list = ['SPRINT', 'TMOBILE', 'VERIZON']
    name = item.split('.')[0]
    for service in service_list:
        with open("./emulated-dataset/5g_trace/all/" + name + "-" + service +"-east.csv", "w", newline="") as file:
            # 创建CSV写入器
            csv_writer = csv.writer(file)
            csv_writer.writerow(['Carrier', 'Bandwidth', 'Rtt'])
            for bw, rtt in zip(BW[service], RTT[service+'_EAST']):
                csv_writer.writerow([service, bw / 8, rtt])
        file.close()

        with open("./emulated-dataset/5g_trace/all/" + name + "-" + service +"-west.csv", "w", newline="") as file:
            # 创建CSV写入器
            csv_writer = csv.writer(file)
            csv_writer.writerow(['Carrier', 'Bandwidth', 'Rtt'])
            for bw, rtt in zip(BW[service], RTT[service+'_WEST']):
                csv_writer.writerow([service, bw / 8, rtt])
        file.close()