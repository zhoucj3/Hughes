import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import os
import re
import cv2
import time
from typing import List

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"ModelMamba 正在使用设备: {device}")

DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_GAMMA = 0.99

DEFAULT_STATE_INFO_DIM = 8
DEFAULT_STATE_HISTORY_LEN = 6

DEFAULT_PPO_EPSILON = 0.2
DEFAULT_ENTROPY_WEIGHT = 0.01

DEFAULT_REWARD_LAMBDA_Q = 2.0
DEFAULT_REWARD_V_H = 2.0
DEFAULT_REWARD_MU_D = 2.0

ACTION_MAP_QUA = [-4, -2, -1, 0, 2, 4, 8]
ACTION_MAP_RES = [180, 360, 540, 720]
ACTION_MAP_FR = [15, 20, 20, 25, 25, 30, 30]

DEFAULT_MODEL_SAVE_PATH = '/home/zcj/package/WebRTC/yec/Desktop/RFABR/mamba_weight/'

RES_AGENT_DECISION_INTERVAL = 4

diff_path = '/home/zcj/package/WebRTC/yec/yec/data/diff.txt'
frame_info_path = '/home/zcj/package/WebRTC/yec/yec/data/frame_size.txt'

# frame_list_path = '/home/zcj/package/WebRTC/yec/Desktop/RFABR/out_frame/BigBuckBunny/'
# frame_list_path = '/home/zcj/package/WebRTC/yec/Desktop/RFABR/out_frame/CSGO/'
frame_list_path = '/home/zcj/package/WebRTC/yec/Desktop/RFABR/out_frame/RoastDuck/'

class MambaActorNetwork(nn.Module):
    def __init__(self, state_info_dim, state_history_len, action_dim):
        super(MambaActorNetwork, self).__init__()
        self.state_info_dim = state_info_dim
        self.state_history_len = state_history_len
        self.action_dim = action_dim
        
        self.gru = nn.GRU(input_size=self.state_info_dim, hidden_size=64, batch_first=True)
        self.fc1 = nn.Linear(64, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc_out = nn.Linear(32, self.action_dim)

    def forward(self, state_input):
        gru_input = state_input.permute(0, 2, 1)
        _, h_n = self.gru(gru_input)
        h_n = h_n.squeeze(0)
        x = F.relu(self.fc1(h_n))
        x = F.relu(self.fc2(x))
        action_probs = F.softmax(self.fc_out(x), dim=-1)
        return action_probs

class MambaCriticNetwork(nn.Module):
    def __init__(self, state_info_dim, state_history_len):
        super(MambaCriticNetwork, self).__init__()
        self.state_info_dim = state_info_dim
        self.state_history_len = state_history_len
        self.gru = nn.GRU(input_size=self.state_info_dim, hidden_size=64, batch_first=True)
        self.fc1 = nn.Linear(64, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc_out = nn.Linear(32, 1)

    def forward(self, state_input):
        gru_input = state_input.permute(0, 2, 1)
        _, h_n = self.gru(gru_input)
        h_n = h_n.squeeze(0)
        x = F.relu(self.fc1(h_n))
        x = F.relu(self.fc2(x))
        value = self.fc_out(x)
        return value

def calculate_ti_si(image_paths: List[str]):
    if not image_paths:
        print("错误: 图片路径列表为空。")
        return 0.0, 0.0
    
    if len(image_paths) == 1:
        print("警告: 列表中只有一张图片，无法计算TI。")
        single_image = cv2.imread(image_paths[0], cv2.IMREAD_GRAYSCALE)
        if single_image is None:
            print(f"错误: 无法读取图片 -> {image_paths[0]}")
            return 0.0, 0.0
        
        sobel_x = cv2.Sobel(single_image, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(single_image, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        si_value = np.std(gradient_magnitude)
        return 0.0, si_value

    ti_values = []
    si_values = []

    prev_frame_gray = cv2.imread(image_paths[0], cv2.IMREAD_GRAYSCALE)
    if prev_frame_gray is None:
        print(f"错误: 无法读取第一张图片 -> {image_paths[0]}，已跳过。")
        return 0.0, 0.0

    sobel_x = cv2.Sobel(prev_frame_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(prev_frame_gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    si_values.append(np.std(gradient_magnitude))

    for i in range(1, len(image_paths)):
        current_frame_gray = cv2.imread(image_paths[i], cv2.IMREAD_GRAYSCALE)
        if current_frame_gray is None:
            print(f"警告: 无法读取图片 -> {image_paths[i]}，已跳过。")
            continue

        frame_diff = cv2.absdiff(current_frame_gray, prev_frame_gray)
        ti_values.append(np.std(frame_diff))

        sobel_x = cv2.Sobel(current_frame_gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(current_frame_gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        si_values.append(np.std(gradient_magnitude))

        prev_frame_gray = current_frame_gray

    final_ti = max(ti_values) if ti_values else 0.0
    final_si = max(si_values) if si_values else 0.0

    return final_ti, final_si

class ModelMamba():
    def __init__(self, flag_train: bool = False, training_mode: str = 'team', config: dict = {}):
        self.flag_train = flag_train
        self.training_mode = training_mode if self.flag_train else 'team'
        
        self.state_info_dim = config.get('state_info_dim', DEFAULT_STATE_INFO_DIM)
        self.state_history_len = config.get('state_history_len', DEFAULT_STATE_HISTORY_LEN)
        
        self.action_dim_qua = len(ACTION_MAP_QUA)
        self.action_dim_res = len(ACTION_MAP_RES)
        self.action_dim_fr = len(ACTION_MAP_FR)
        
        self.lr = config.get('lr', DEFAULT_LEARNING_RATE)
        self.gamma = config.get('gamma', DEFAULT_GAMMA)
        self.ppo_epsilon = config.get('ppo_epsilon', DEFAULT_PPO_EPSILON)
        self.entropy_weight = config.get('entropy_weight', DEFAULT_ENTROPY_WEIGHT)

        self.reward_lambda = config.get('reward_lambda_q', DEFAULT_REWARD_LAMBDA_Q)
        self.reward_v = config.get('reward_v_h', DEFAULT_REWARD_V_H)
        self.reward_mu = config.get('reward_mu_d', DEFAULT_REWARD_MU_D)
        
        self.model_save_path = config.get('model_path', DEFAULT_MODEL_SAVE_PATH)
        os.makedirs(self.model_save_path, exist_ok=True)

        self.actor_qua = MambaActorNetwork(self.state_info_dim, self.state_history_len, self.action_dim_qua).to(device)
        self.actor_res = MambaActorNetwork(self.state_info_dim, self.state_history_len, self.action_dim_res).to(device)
        self.actor_fr = MambaActorNetwork(self.state_info_dim, self.state_history_len, self.action_dim_fr).to(device)
        self.critic = MambaCriticNetwork(self.state_info_dim, self.state_history_len).to(device)

        if self.flag_train:
            all_params = list(self.actor_qua.parameters()) + \
                         list(self.actor_res.parameters()) + \
                         list(self.actor_fr.parameters()) + \
                         list(self.critic.parameters())
            self.optimizer = optim.Adam(all_params, lr=self.lr)

        self._load_model()

        self.state_history = np.zeros((self.state_info_dim, self.state_history_len))
        self.last_actions = {
            'qua': 3, 'res': 1, 'fr': 4
        }
        self.last_qp_value = 30
        self.res_decision_counter = 0
        self.last_frame_index = 0

        self.experience_buffer = {'states': [], 'actions': [], 'rewards': [], 'log_probs': []}
        self.train_batch_size = config.get('train_batch_size', 32)
        
        print(f"ModelMamba 已初始化。训练模式: {self.flag_train}, 课程模式: '{self.training_mode}'")

    def _get_last_line(self, file_path, default_line):
        last_line = default_line
        with open(file_path, 'rb') as file:
            temp = file.readlines()[-1].decode().strip()
            last_line = temp
            file.close()
        return last_line

    def _get_info(self, rtc_info, name):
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

    def _get_state(self, rtc_info):
        default_buffer_size_line = 'time:87530158 diff= 0 receiver_buffer= 1'
        last_diff_line = self._get_last_line(diff_path, default_buffer_size_line)
        if last_diff_line:
            match = re.search(r"receiver_buffer=\s*(\d+)", last_diff_line)
            if match:
                try:
                    recv_buffer = int(match.group(1))
                except ValueError:
                    recv_buffer = 1
                    print(f"Error: Could not parse receiver_buffer from diff_line: '{last_diff_line}'")
            else:
                recv_buffer = 1
                print(f"Warning: 'receiver_buffer=' not found in last_diff_line: '{last_diff_line}'")
        
        default_frame_info_last_line = 'timestamp:11037492000 index:5 width:960 height:540 max_fps:30'
        frame_info_last_line:str = self._get_last_line(frame_info_path, default_frame_info_last_line)
        current_frame_index = int(frame_info_last_line.split('index:')[-1].split(' ')[0])
        current_res = str(ACTION_MAP_RES[self.last_actions['res']]) + 'P'

        image_directory = os.path.join(frame_list_path, current_res)
        frame_list = []
        start_abs_index = self.last_frame_index
        end_abs_index = current_frame_index
        for i in range(start_abs_index, end_abs_index + 1):
            file_index = (i % 300) + 1
            
            file_name = f"frame_{file_index:03d}.png"
            
            full_path = os.path.join(image_directory, file_name)
            
            if os.path.exists(full_path):
                frame_list.append(full_path)
            else:
                print(f"警告: 找不到帧文件，已跳过 -> {full_path}")

        ti_value, si_value = calculate_ti_si(frame_list)

        self.last_frame_index = current_frame_index
        if ti_value == 0.0 :
            self.last_frame_index = self.last_frame_index

        rtt_list = self._get_info(rtc_info, 'rtt=')
        rtt_ms = np.average(rtt_list)
        loss_list = self._get_info(rtc_info, 'loss=')
        packet_loss = np.average(loss_list)
        qp_list = self._get_info(rtc_info, 'qp=')
        qp_value = np.average(qp_list)
        res_list = self._get_info(rtc_info, 'height=')
        res = np.average(res_list)
        fps_list = self._get_info(rtc_info, 'fps=')
        fps = np.average(fps_list)
        
        return ti_value, si_value, recv_buffer, rtt_ms, packet_loss, qp_value, res, fps
    
    def _get_state_from_env(self, data_str: str):
        print(f"ModelMamba Receive the data: \n{data_str}...")
        if data_str.startswith('bw'):
            rtc_info = data_str.split('\n')[-2]
            ti_value, si_value, recv_buffer, rtt_ms, packet_loss, qp_value, res, fps = self._get_state(rtc_info)
        else:
            print("[ModelMamba] Receive data error!")
            ti_value, si_value, recv_buffer, rtt_ms, packet_loss = 0.0, 0.0, 0.0, 0.0, 0.0
            qp_value, res, fps = 30, 360, 25
            
        state_indicators = {
            'si': si_value, 'ti': ti_value, 'recv_buffer': recv_buffer,
            'rtt_ms': rtt_ms, 'packet_loss': packet_loss,
            'qp': qp_value, 'resolution': res, 'framerate': fps,
        }
        return state_indicators

    def _calculate_reward(self, state_indicators: dict):
        quality_proxy = (127.0 - state_indicators['qp']) / 127.0
        fluency = state_indicators['recv_buffer'] / 12.0
        delay_sec = state_indicators['rtt_ms'] / 150.0
        reward = self.reward_lambda * quality_proxy + self.reward_v * fluency - self.reward_mu * delay_sec
        return reward

    def _parse_and_update_state(self, data_str: str):
        current_state_indicators = self._get_state_from_env(data_str)
        reward = self._calculate_reward(current_state_indicators)
        current_state_vector = np.array([
            current_state_indicators['si'], current_state_indicators['ti'],
            current_state_indicators['qp'], current_state_indicators['resolution'],
            current_state_indicators['framerate'], current_state_indicators['recv_buffer'],
            current_state_indicators['rtt_ms'], current_state_indicators['packet_loss']
        ])
        self.state_history = np.roll(self.state_history, -1, axis=1)
        self.state_history[:, -1] = current_state_vector
        return np.copy(self.state_history), reward  

    def _train_step(self):
        if len(self.experience_buffer['states']) == 0:
            return

        s_batch = torch.FloatTensor(np.array(self.experience_buffer['states'])).to(device)
        a_qua_batch = torch.LongTensor([a['qua'] for a in self.experience_buffer['actions']]).to(device)
        a_res_batch = torch.LongTensor([a['res'] for a in self.experience_buffer['actions']]).to(device)
        a_fr_batch = torch.LongTensor([a['fr'] for a in self.experience_buffer['actions']]).to(device)
        old_log_probs_qua = torch.FloatTensor([lp['qua'] for lp in self.experience_buffer['log_probs']]).to(device)
        old_log_probs_res = torch.FloatTensor([lp['res'] for lp in self.experience_buffer['log_probs']]).to(device)
        old_log_probs_fr = torch.FloatTensor([lp['fr'] for lp in self.experience_buffer['log_probs']]).to(device)
        r_batch = self.experience_buffer['rewards']

        discounted_rewards = []
        cumulative_reward = 0
        for reward in reversed(r_batch):
            cumulative_reward = reward + self.gamma * cumulative_reward
            discounted_rewards.insert(0, cumulative_reward)
        discounted_rewards = torch.FloatTensor(discounted_rewards).to(device)
        discounted_rewards = (discounted_rewards - discounted_rewards.mean()) / (discounted_rewards.std() + 1e-6)

        with torch.no_grad():
            v_values = self.critic(s_batch).squeeze()
        advantages = discounted_rewards - v_values

        critic_loss = F.mse_loss(self.critic(s_batch).squeeze(), discounted_rewards)

        def calculate_actor_loss(actor, old_log_probs, actions, advantages):
            dist = torch.distributions.Categorical(probs=actor(s_batch))
            new_log_probs = dist.log_prob(actions)
            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.ppo_epsilon, 1.0 + self.ppo_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            entropy_loss = -self.entropy_weight * dist.entropy().mean()
            return policy_loss + entropy_loss

        total_actor_loss = 0
        if self.training_mode in ['team', 'qua_only']:
            total_actor_loss += calculate_actor_loss(self.actor_qua, old_log_probs_qua, a_qua_batch, advantages.detach())
        if self.training_mode in ['team', 'res_only']:
            total_actor_loss += calculate_actor_loss(self.actor_res, old_log_probs_res, a_res_batch, advantages.detach())
        if self.training_mode in ['team', 'fr_only']:
            total_actor_loss += calculate_actor_loss(self.actor_fr, old_log_probs_fr, a_fr_batch, advantages.detach())
        
        total_loss = critic_loss + total_actor_loss
        
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        
        self.experience_buffer = {'states': [], 'actions': [], 'rewards': [], 'log_probs': []}
        print(f"训练完成 ({self.training_mode}模式)。Total Loss: {total_loss.item():.4f}")

    def process_and_decide(self, data: str) -> str:
        current_state_vec, reward = self._parse_and_update_state(data)
        
        if self.flag_train:
            self.experience_buffer['states'].append(current_state_vec)
            self.experience_buffer['rewards'].append(reward)

        self.actor_qua.eval()
        self.actor_res.eval()
        self.actor_fr.eval()
        
        chosen_actions = {}
        log_probs_for_buffer = {}

        with torch.no_grad():
            state_tensor = torch.FloatTensor(current_state_vec).unsqueeze(0).to(device)
            
            if self.training_mode in ['team', 'qua_only']:
                probs_qua = self.actor_qua(state_tensor)
                dist_qua = torch.distributions.Categorical(probs=probs_qua)
                action_idx_qua = dist_qua.sample()
                chosen_actions['qua'] = action_idx_qua.item()
            else:
                chosen_actions['qua'] = self.last_actions['qua']
            
            self.res_decision_counter += 1
            if self.training_mode in ['team', 'res_only'] and self.res_decision_counter >= RES_AGENT_DECISION_INTERVAL:
                self.res_decision_counter = 0
                probs_res = self.actor_res(state_tensor)
                dist_res = torch.distributions.Categorical(probs=probs_res)
                action_idx_res = dist_res.sample()
                chosen_actions['res'] = action_idx_res.item()
            else:
                chosen_actions['res'] = self.last_actions['res']

            if self.training_mode in ['team', 'fr_only']:
                probs_fr = self.actor_fr(state_tensor)
                dist_fr = torch.distributions.Categorical(probs=probs_fr)
                action_idx_fr = dist_fr.sample()
                chosen_actions['fr'] = action_idx_fr.item()
            else:
                chosen_actions['fr'] = self.last_actions['fr']
            
            probs_qua = self.actor_qua(state_tensor); dist_qua = torch.distributions.Categorical(probs=probs_qua)
            log_probs_for_buffer['qua'] = dist_qua.log_prob(torch.tensor(chosen_actions['qua']).to(device)).item()

            probs_res = self.actor_res(state_tensor); dist_res = torch.distributions.Categorical(probs=probs_res)
            log_probs_for_buffer['res'] = dist_res.log_prob(torch.tensor(chosen_actions['res']).to(device)).item()

            probs_fr = self.actor_fr(state_tensor); dist_fr = torch.distributions.Categorical(probs=probs_fr)
            log_probs_for_buffer['fr'] = dist_fr.log_prob(torch.tensor(chosen_actions['fr']).to(device)).item()

        if self.flag_train:
            self.experience_buffer['actions'].append(chosen_actions)
            self.experience_buffer['log_probs'].append(log_probs_for_buffer)
            if len(self.experience_buffer['states']) >= self.train_batch_size:
                self._train_step()

        self.last_actions = chosen_actions
        
        qp_adjustment = ACTION_MAP_QUA[self.last_actions['qua']]
        self.last_qp_value = max(12, self.last_qp_value + qp_adjustment)
        self.last_qp_value = min(63, self.last_qp_value)

        decision_qp = self.last_qp_value
        decision_res = ACTION_MAP_RES[self.last_actions['res']]
        decision_fr = ACTION_MAP_FR[self.last_actions['fr']]

        decision_str = f"qp={decision_qp},res={decision_res},fr={decision_fr}"
        return decision_str

    def _load_model(self):
        try:
            self.actor_qua.load_state_dict(torch.load(os.path.join(self.model_save_path, 'actor_qua.pth'), map_location=device))
            self.actor_res.load_state_dict(torch.load(os.path.join(self.model_save_path, 'actor_res.pth'), map_location=device))
            self.actor_fr.load_state_dict(torch.load(os.path.join(self.model_save_path, 'actor_fr.pth'), map_location=device))
            self.critic.load_state_dict(torch.load(os.path.join(self.model_save_path, 'critic.pth'), map_location=device))
            print("ModelMamba: 所有模型成功加载")
        except Exception as e:
            print(f"ModelMamba: 加载模型失败，将使用新模型")

    def save_model(self):
        if not self.flag_train:
            return
        try:
            torch.save(self.actor_qua.state_dict(), os.path.join(self.model_save_path, 'actor_qua.pth'))
            torch.save(self.actor_res.state_dict(), os.path.join(self.model_save_path, 'actor_res.pth'))
            torch.save(self.actor_fr.state_dict(), os.path.join(self.model_save_path, 'actor_fr.pth'))
            torch.save(self.critic.state_dict(), os.path.join(self.model_save_path, 'critic.pth'))
            print(f"ModelMamba: 模型已保存到 {self.model_save_path}")
        except Exception as e:
            print(f"ModelMamba: 保存模型时出错: {e}")


if __name__ == '__main__':

    model = ModelMamba(flag_train=False, training_mode='team')

    hist_len = DEFAULT_STATE_HISTORY_LEN

    bw_values_str = ",".join(map(str, [2000, 2500, 1800, 2200, 2100][:hist_len]))
    vb_values_str = ",".join(map(str, [30, 40, 35, 50, 42][:hist_len]))
    rtt_values_str = ",".join(map(str, [50, 60, 45, 55, 52][:hist_len]))
    loss_values_str = ",".join(map(str, [0, 0, 1, 0, 0][:hist_len]))
    qp_values_str = ",".join(map(str, [25, 26, 24, 25, 25][:hist_len]))
    height_values_str = ",".join(map(str, [720, 720, 480, 720, 720][:hist_len]))
    fps_values_str = ",".join(map(str, [30, 25, 25, 30, 30][:hist_len]))

    rtc_info_line = (
        f"bw={bw_values_str},|vb={vb_values_str},|rtt={rtt_values_str},|loss={loss_values_str},|"
        f"qp={qp_values_str},|height={height_values_str},|fps={fps_values_str},|"
    )

    fixed_data_str = f"{rtc_info_line}\nDUMMY_LAST_LINE_FOR_PARSING"

    decision_str = model.process_and_decide(fixed_data_str)
    print(f"Decision: {decision_str}")