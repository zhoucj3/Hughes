import csv
import random
import os
import subprocess
import signal
import time

time.sleep(5)

trace = '4g_trace'  # 数据集
mode = 'test'      # train or test
if mode == 'train':
    max_ep = 1
    dic_4g = './emulated-dataset/' + '4g_trace' + '/' + mode + '/'
    dic_5g = './emulated-dataset/' + '5g_trace' + '/' + mode + '/'
    items = []
    if os.path.exists(dic_4g):
        items += [os.path.join(dic_4g, f) for f in os.listdir(dic_4g)]
    if os.path.exists(dic_5g):
        items += [os.path.join(dic_5g, f) for f in os.listdir(dic_5g)]
else:
    max_ep = 1
    dic = './emulated-dataset/' + trace + '/' + mode + '/'
    items = [os.path.join(dic, f) for f in os.listdir(dic)]
    
# net_interface = 'enx0826ae39e4eb'
net_interface = 'eth1'
def run_command_in_directory(execute_path: str, command: str):
    original_dir = os.getcwd()  # 保存当前工作目录
    # 切换到目标目录
    os.chdir(execute_path)
    
    # 执行命令并捕获输出
    subprocess.run(
        command,
        shell=True,
        text=True,
        capture_output=True
    )
    os.chdir(original_dir)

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


for ep in range(0, max_ep):
    if mode == 'train':
        random.shuffle(items)
    elif mode == 'test':
        items = sorted(items)
    count = 0
    for item in items:
        print(mode + ' mode')
        bw_list = []
        rtt_list = []
        with open(item, 'r') as file:
            csv_reader = csv.reader(file)
            for row in csv_reader:
                if (row[-1] == 'Rtt'):
                    continue
                else:
                    if not all(cell == '' for cell in row):
                        bw_list.append(float(row[-2]))
                        rtt_list.append(float(row[-1]))
        # 取bwlist最大最小值
        bw_list_max = max(bw_list)
        bw_list_min = min(bw_list)
        bw_high_threshold = 6.0
        bw_low_threshold = 0.8

        for i in range(len(bw_list)):
            bw = bw_list[i]
            # 放缩
            bw = (bw - bw_list_min) * (bw_high_threshold - bw_low_threshold) / \
                (bw_list_max - bw_list_min) + bw_low_threshold
            bw = round(bw, 4)
            rtt = rtt_list[i]
            loss = 0
            command_str = 'tc qdisc replace dev ' + str(net_interface) + ' root netem rate ' \
                + str(bw) + 'Mbit delay ' + str(rtt) + 'ms ' + 'loss ' + str(loss) + '%'
            os.system(command_str)
            os.system('tc qdisc show dev ' + str(net_interface))
            os.system('sleep 1')
            print('ep:', ep, ' count:', count)
            count += 1
        os.system('tc qdisc del dev '+ str(net_interface) + ' root')
print('finish')
signal.signal(signal.SIGINT, signal.SIG_IGN)
run_command_in_directory('/home/zcj/package/WebRTC/', 'make stop_sender')
os.system('cp -r /home/zcj/package/WebRTC/yec/yec/data /mnt/hgfs/share')
