import os
import random
path = './emulated-dataset/4g_trace/all/'
items = os.listdir(path)
items = random.sample(items, 10)
ratio = 0.8
number = len(items)
train_number = int(ratio * number)
test_number = number - train_number
count = 0
os.system('mkdir ' + path + 'test')
os.system('mkdir ' + path + 'train')
for item in items:
    #if item.startswith('car'):
        if count < train_number:
            str = 'mv ' + path + item + ' ' + path + 'train/'
            os.system(str)
        else:
            str = 'mv ' + path + item + ' ' + path + 'test/'
            os.system(str)
        count += 1