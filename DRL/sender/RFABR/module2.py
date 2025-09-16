import torch
import torch.nn.functional as F
import numpy as np
import os
import random
small_number = 1e-8
r_alpha = 0.05
r_beta = 5
r_gamma = -1
actor_path = './actor_hughes.pth'
critic_path = './critic_hughes.pth'

def compute_advantage(gamma, lmbda, td_delta):
    td_delta = td_delta.detach().numpy()
    advantage_list = []
    advantage = 0.0
    for delta in td_delta[::-1]:
        advantage = gamma * lmbda * advantage + delta
        advantage_list.append(advantage)
    advantage_list.reverse()
    return torch.tensor(np.array(advantage_list), dtype=torch.float)

class PolicyNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(PolicyNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return F.softmax(self.fc2(x), dim=1)

class ValueNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim):
        super(ValueNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)

class PPO:
    def __init__(self, state_dim, hidden_dim, action_dim, actor_lr, critic_lr,
                 lmbda, epochs, eps, gamma, device, load_flag):
        
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim).to(device)
        self.critic = ValueNet(state_dim, hidden_dim).to(device)
        if (load_flag == True and os.path.exists(actor_path)):
            self.actor.load_state_dict(torch.load(actor_path))
            print('load ok!')
        if (load_flag == True and os.path.exists(critic_path)):
            self.critic.load_state_dict(torch.load(critic_path))
            print('load ok!')
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),
                                                lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(),
                                                 lr=critic_lr)
        self.gamma = gamma
        self.lmbda = lmbda
        self.epochs = epochs
        self.eps = eps
        self.device = device


    def take_action(self, state, epsilon=0.1):
        state = torch.tensor([state], dtype=torch.float).to(self.device)
        probs = self.actor(state)
        if random.random() < epsilon:
            action = random.randint(0, 5 - 1)
        else:
            action_dist = torch.distributions.Categorical(probs)
            action = action_dist.sample()
            action = action.item()
        return action

    def update(self, transition_dict):
        states = torch.tensor(transition_dict['states'],
                              dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(
            self.device)
        rewards = torch.tensor(transition_dict['rewards'],
                               dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'],
                                   dtype=torch.float).to(self.device)
        td_target = rewards + self.gamma * self.critic(next_states)


        td_delta = td_target - self.critic(states)
        advantage = compute_advantage(self.gamma, self.lmbda, td_delta.cpu()).to(self.device)
        old_log_probs = torch.log(self.actor(states).gather(1, actions) + small_number).detach()

        for _ in range(self.epochs):
            log_probs = torch.log(self.actor(states).gather(1, actions) + small_number)
            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1 - self.eps, 1 + self.eps) * advantage  # 截断
            actor_loss = torch.mean(-torch.min(surr1, surr2))  # PPO损失函数
            critic_loss = torch.mean(F.mse_loss(self.critic(states), td_target.detach()))
            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            actor_loss.backward()
            critic_loss.backward()
            self.actor_optimizer.step()
            self.critic_optimizer.step()

def get_info(rtc_info, name):
    str_info = rtc_info.split(name)[-1]
    str_info = str_info.split('|')[0]
    str_info = str_info.split(',')
    info_list = []
    for it in str_info:
        if (it == ''):
            continue
        else:
            info_list.append(int(it))
    print(name, info_list)
    return info_list

def get_state(rtc_info):
    bw_list = get_info(rtc_info, 'bw=')
    vb_list = get_info(rtc_info, 'vb=')
    avg_vb = np.average(vb_list)
    rtt_list = get_info(rtc_info, 'rtt=')
    avg_rtt = np.average(rtt_list)
    loss_list = get_info(rtc_info, 'loss=')
    qp_list = get_info(rtc_info, 'qp=')
    height_list = get_info(rtc_info, 'height=')
    fps_list = get_info(rtc_info, 'fps=')
    avg_fps = np.average(fps_list)
    state = bw_list + rtt_list + loss_list + qp_list + height_list + fps_list
    if avg_rtt > 300:
        reward = r_alpha * avg_vb + r_beta * avg_fps + r_gamma * 300
    else:
        reward = r_alpha * avg_vb + r_beta * avg_fps + r_gamma * avg_rtt
    reward = round(reward, 4)
    return state, reward, avg_rtt, avg_vb
def probs_action(action, model1_res):
    if action == 0:
        name = ['fps-2','fps-1res-1','res-2']
        probs = [1/3, 1/3, 1/3]
        if model1_res == 0:
            probs[2] += 0.5 * probs[0]
            probs[0] -= 0.5 * probs[0]
        elif model1_res == 1:
            probs[0] += 0.5 * probs[2]
            probs[2] -= 0.5 * probs[2]
        sampled_value = np.random.choice(name, p=probs)
        print('module1_res=', model1_res, ' action=', action, ' ', sampled_value)
        if sampled_value == 'fps-2':
            return 0, -2
        if sampled_value == 'fps-1res-1':
            return -1, -1
        if sampled_value == 'res-2':
            return -2, 0
    if action == 1:
        name = ['fps-1','res-1']
        probs = [1/2, 1/2]
        if model1_res == 0:
            probs[1] += 0.5 * probs[0]
            probs[0] -= 0.5 * probs[0]
        elif model1_res == 1:
            probs[0] += 0.5 * probs[1]
            probs[1] -= 0.5 * probs[1]
        sampled_value = np.random.choice(name, p=probs)
        print('module1_res=', model1_res, ' action=', action, ' ', sampled_value)
        if sampled_value == 'fps-1':
            return 0, -1
        if sampled_value == 'res-1':
            return -1, 0
    if action == 3:
        name = ['res+1','fps+1']
        probs = [1/2, 1/2]
        if model1_res == 0:
            probs[1] += 0.5 * probs[0]
            probs[0] -= 0.5 * probs[0]
        elif model1_res == 1:
            probs[0] += 0.5 * probs[1]
            probs[1] -= 0.5 * probs[1]
        sampled_value = np.random.choice(name, p=probs)
        print('module1_res=', model1_res, ' action=', action, ' ', sampled_value)
        if sampled_value == 'res+1':
            return 1, 0
        if sampled_value == 'fps+1':
            return 0, 1
    if action == 4:
        name = ['res+2','res+1fps+1','fps+2']
        probs = [1/3, 1/3, 1/3]
        if model1_res == 0:
            probs[2] += 0.5 * probs[0]
            probs[0] -= 0.5 * probs[0]
        elif model1_res == 1:
            probs[0] += 0.5 * probs[2]
            probs[2] -= 0.5 * probs[2]
        sampled_value = np.random.choice(name, p=probs)
        print('module1_res=', model1_res, ' action=', action, ' ', sampled_value)
        if sampled_value == 'res+2':
            return 2, 0
        if sampled_value == 'res+1fps+1':
            return 1, 1
        if sampled_value == 'fps+2':
            return 0, 2
    print('action=', action)
    return 0,0

def pre_apply(res_index, fps_index, action):
    if action == 0 or action == 1:
        if fps_index == 2:
            return True, min(res_index + (2 - action),2), fps_index
        elif res_index == 2:
            return True, res_index, min(fps_index + (2 - action), 2)
    if action == 3 or action == 4:
        if fps_index == 0:
            return True, max(res_index - (action - 2), 0), fps_index
        elif res_index == 0:
            return True, res_index, max(fps_index - (action - 2), 0)
    return False, res_index, fps_index
        

def apply_dec(model1_res, res_index, fps_index, action):
    flag, res_temp, fps_temp = pre_apply(res_index, fps_index, action)
    if flag == True:
        print('action=', action)
        print('res_index=', res_temp, ' fps_index=', fps_temp)
        return res_temp, fps_temp
    delta_res, delta_fps = probs_action(action, model1_res)
    res_index -= delta_res
    fps_index -= delta_fps
    fps_index = max(0, fps_index)
    fps_index = min(2, fps_index)
    res_index = max(0, res_index)
    res_index = min(2, res_index)
    print('res_index=', res_index, ' fps_index=', fps_index)
    return res_index, fps_index

def rttvb_change_action(action, avg_rtt, avg_vb):
    if avg_rtt > 500:
        return 0
    if avg_rtt > 300 and avg_vb > 1250:
        return 0 
    elif avg_rtt > 300 and avg_vb < 1250:
        return 1
    elif avg_rtt <= 300 and avg_vb < 800:
        return 3
    return action
