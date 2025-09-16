import torch
import pandas as pd
import random
import torch.nn as nn
import os

batch_size = 32
epochs = 50000
TRAIN_FLAG = False
TEST_FLAG = True
step = 5
class SimpleClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleClassifier, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return x

# 设置输入特征的维度、隐藏层维度和输出类别的数量
input_size = 2 + 5  # 根据描述，每个输入向量是一个5 + 2的矩阵
hidden_size = 32  # 调整隐藏层的大小，根据实际需要
output_size = 1  # 二分类任务

# 初始化模型
model = SimpleClassifier(input_size, hidden_size, output_size)
# 定义损失函数和优化器
criterion = nn.BCELoss()
# 调整学习率，根据实际需要
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
best_model_name = './'+ str(hidden_size) + '_model_state_dict_best.pth'

if TRAIN_FLAG == True:
    if os.path.exists(best_model_name):
        model.load_state_dict(torch.load(best_model_name, map_location=torch.device('cpu')))
        model = model.to('cpu')
    df = pd.read_csv('./dataset/new_train.csv')
    for epoch in range(1, epochs + 1):
        if (epoch ) % step  == 0:
            torch.save(model.state_dict(), './model/model_state_dict_{}.pth'.format(epoch))
        input_list = []
        label_list = []
        # 从0到2560中随机取batch_size个数，df的index从0开始
        random_numbers = random.sample(range(0, 2560), batch_size)
        for index in random_numbers:
            input = []
            temp = df.iloc[index]
            for i in range(0, len(temp - 1) - 1):
                input.append(temp.iloc[i])
            label_list.append(temp.iloc[-1])
            input_list.append(input)
        input_list = torch.tensor(input_list, dtype=torch.float32)
        label_list = torch.tensor(label_list, dtype=torch.float32)
        output = model(input_list)
        loss = criterion(output, label_list.float().view(-1, 1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print('epoch: ', epoch, ' loss = ', loss)

if TEST_FLAG == True:
    max_accuracy = 0
    max_epoch = 0
    # for i in range(10, epochs + 1, step):
    #     model.load_state_dict(torch.load('./model/model_state_dict_{}.pth'.format(i), map_location=torch.device('cpu')))
    #     model = model.to('cpu')
    #     df = pd.read_csv('./dataset/new_test.csv')
    #     count = 0
    #     for index in range(0, len(df)):
    #         temp = df.iloc[index]
    #         input = []
    #         for j in range(0, len(temp - 1) - 1):
    #             input.append(temp.iloc[j])
    #         label = temp.iloc[-1]
    #         input =  torch.tensor(input, dtype=torch.float32)
    #         label = torch.tensor(label, dtype=torch.float32)
    #         output = model(input)
    #         predict_value = (int)(output >= 0.5)
    #         if predict_value == label.item():
    #             count += 1
    #     print('epoch: ', i, 'accuracy rate: ', count / len(df))
    #     if count / len(df) > max_accuracy:
    #         max_accuracy = count / len(df)
    #         max_epoch = i
    # print('max_accuracy rate: ', max_accuracy, ' max_epoch: ', max_epoch)

    if os.path.exists(best_model_name):
        # 评估best模型
        model.load_state_dict(torch.load(best_model_name, map_location=torch.device('cpu')))
        df = pd.read_csv('./dataset/new_test.csv')
        count = 0
        for index in range(0, len(df)):
            temp = df.iloc[index]
            input = []
            for j in range(0, len(temp - 1) - 1):
                input.append(temp.iloc[j])
            label = temp.iloc[-1]
            input =  torch.tensor(input, dtype=torch.float32)
            label = torch.tensor(label, dtype=torch.float32)
            output = model(input)
            predict_value = (int)(output >= 0.5)
            if predict_value == label.item():
                count += 1
        print('correct number:', count)
        print('total number:', len(df))
        print('model accuracy rate: ', count / len(df))
        # 新模型比老模型好
        if max_accuracy > count / len(df):
            print('update best model')
            os.system('cp ./model/model_state_dict_' + str(max_epoch) + '.pth ./' + str(best_model_name))
    else:
        # 直接更新模型
        print('update best model')
        os.system('cp ./model/model_state_dict_' + str(max_epoch) + '.pth ./' + str(best_model_name))
    # os.system('rm ./model/model_state_dict_*')