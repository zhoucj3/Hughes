import sys
# 检查是否有足够的参数传递给脚本
if len(sys.argv) < 2:
    print("Usage: python script.py <string_parameter>")
    sys.exit(1)  # 退出并返回错误代码

# 获取命令行参数
path = sys.argv[1]
# 获取发送方第一个帧的时间戳
with open(str(path) + "sender_frame.txt", "r") as file:
    content = file.read()
lines = content.split("\n")
for line in lines:
    if (line.startswith('timestamp=')):
        ts_sender = int(line.split('=')[-1])
        break
file.close()

with open(str(path) + "receiver_frame.txt", "r") as file:
    content = file.read()
lines = content.split("\n")
# 11 - 17 行获取接收方的第一个帧和最后一个帧的时间戳
ts_receiver = int(lines[0].split('=')[-1])
for i in range(1, len(lines) + 1):
    if (lines[-i].startswith('timestamp=')):
        ts_receiver_end = int(lines[-i].split('=')[-1])
        break
detla = ts_receiver - ts_sender

gopstart = 0
gopend = 0
timestamp = 0
key_frame = 0
goplist = []
width_list = []
height_list = []
for i in range(len(lines)):
    line = lines[i]
    if line.startswith("timestamp="):
        timestamp = int(line.split("=")[1])
    elif line.startswith("key_frame="):
        key_frame = int(line.split("=")[1])
        if key_frame == 1:
            if gopstart == 0:
                gopstart = timestamp
            else:
                gopend = timestamp
                goplist.append([gopstart - detla, gopend - detla])
                gopstart = timestamp
            # 将i+1的width和height加入 list
            width = int(lines[i + 1].split(" ")[0].split("=")[1])
            height = int(lines[i + 1].split(" ")[1].split("=")[1])
            width_list.append(width)
            height_list.append(height)
            i += 1
file.close()

goplist.append([gopstart- detla, ts_receiver_end - detla + 1])

with open(str(path) + "sender_frame.txt", "r") as file:
    content = file.read()
lines = content.split("\n")

# goplist的最后一个gop的gopend为（接收方接收到的最后一帧）
ts_stop = goplist[-1][1]
# 记录每个gop的index
with open(str(path) + "gop.txt", "w") as f:
    gop_no = 0
    f.write("gop" + str(gop_no + 1) + ":" + "width=" + str(width_list[gop_no]) + ",height=" + str(height_list[gop_no]) + "\n")
    ts = 0
    index = 0
    for line in lines:
        if line.startswith("frame_index="):
            index = int(line.split("=")[1])
        if line.startswith("timestamp="):
            ts = int(line.split("=")[1])
            if ts > ts_stop:
                break
            if ts < goplist[gop_no][1]:
                f.write(str(index) + "\n")
            else:
                gop_no += 1
                f.write("gop" + str(gop_no + 1) + ":" + "width=" + str(width_list[gop_no]) + ",height=" + str(height_list[gop_no]) + "\n")
                f.write(str(index) + "\n")
f.close()
file.close()