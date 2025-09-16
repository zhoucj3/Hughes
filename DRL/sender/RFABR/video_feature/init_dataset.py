import csv
import os
# 指定目录路径
directory_path = './video'
# 获取目录下所有子目录的名字
items = os.listdir(directory_path)

time = list(range(10))

# 列名
header = ["", "30fps", "25fps", "20fps", "15fps"]
# 行名
rows = ["720P", "540P", "480P", "360P"]
# 先清除没用的
for i in items:
    os.system('del .\dataset\\' + str(i) + '\*.csv')

# CSV 文件路径
for i in items:
    for j in time:
        csv_file_path = "./dataset/" + str(i) + str('/') + str(j) + ".csv"
        # 写入 CSV 文件
        with open(csv_file_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            
            # 写入列名
            writer.writerow(header)

            # 写入行名
            for row in rows:
                writer.writerow([row])

