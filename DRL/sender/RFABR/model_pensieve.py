import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import os
import re
import matplotlib.pyplot as plt
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"ModelPensieve 正在使用设备: {device}")

DEFAULT_GAMMA = 0.99
DEFAULT_A_DIM = 6
DEFAULT_ENTROPY_WEIGHT = 0.5
DEFAULT_ENTROPY_EPS = 1e-6
DEFAULT_STATE_INFO_DIM = 5
DEFAULT_STATE_HISTORY_LEN = 8

DEFAULT_MILLISECONDS_IN_SECOND = 1000.0
DEFAULT_M_IN_K = 1000.0
DEFAULT_VIDEO_BIT_RATES_KBPS = [150,450,600,900,1200,1500]
DEFAULT_REBUF_PENALTY_FACTOR = 4.3
DEFAULT_SMOOTH_PENALTY_FACTOR = 1.0
DEFAULT_BUFFER_NORM_FACTOR = 10.0
DEFAULT_CHUNK_TIL_VIDEO_END_CAP = 48.0

class ActorNetworkPytorch(nn.Module):
    def __init__(self, state_info_dim, state_history_len, action_dim):
        super(ActorNetworkPytorch, self).__init__()
        self.s_info_dim = state_info_dim
        self.s_hist_len = state_history_len
        self.a_dim = action_dim

        self.fc_split0 = nn.Linear(1, 128) 
        self.fc_split1 = nn.Linear(1, 128)
        self.conv_split2 = nn.Conv1d(in_channels=1, out_channels=128, kernel_size=4)
        self.conv_split3 = nn.Conv1d(in_channels=1, out_channels=128, kernel_size=4)
        self.conv_split4 = nn.Conv1d(in_channels=1, out_channels=128, kernel_size=4)

        self.conv_out_len = self.s_hist_len - 4 + 1
        self.conv_out_len_split4 = self.a_dim - 4 + 1

        merged_size = 128 * 2 + (128 * self.conv_out_len) * 2 + (128 * self.conv_out_len_split4)
        
        self.fc_merge1 = nn.Linear(merged_size, 128)
        self.fc_out = nn.Linear(128, self.a_dim)

    def forward(self, state_input):
        
        split0_in = state_input[:, 0, -1].unsqueeze(1)
        s0 = F.relu(self.fc_split0(split0_in))

        split1_in = state_input[:, 1, -1].unsqueeze(1)
        s1 = F.relu(self.fc_split1(split1_in))

        split2_in = state_input[:, 2, :].unsqueeze(1)
        s2 = F.relu(self.conv_split2(split2_in))
        s2_flat = s2.reshape(s2.size(0), -1)

        split3_in = state_input[:, 3, :].unsqueeze(1)
        s3 = F.relu(self.conv_split3(split3_in))
        s3_flat = s3.reshape(s3.size(0), -1)

        split4_in = state_input[:, 4, :self.a_dim].unsqueeze(1)
        s4 = F.relu(self.conv_split4(split4_in))
        s4_flat = s4.reshape(s4.size(0), -1)

        merged = torch.cat((s0, s1, s2_flat, s3_flat, s4_flat), dim=1)
        
        dense0 = F.relu(self.fc_merge1(merged))
        action_probs = F.softmax(self.fc_out(dense0), dim=1)
        return action_probs

class CriticNetworkPytorch(nn.Module):
    def __init__(self, state_info_dim, state_history_len, action_dim):
        super(CriticNetworkPytorch, self).__init__()
        self.s_info_dim = state_info_dim
        self.s_hist_len = state_history_len
        self.a_dim = action_dim

        self.fc_split0 = nn.Linear(1, 128) 
        self.fc_split1 = nn.Linear(1, 128)
        self.conv_split2 = nn.Conv1d(in_channels=1, out_channels=128, kernel_size=4)
        self.conv_split3 = nn.Conv1d(in_channels=1, out_channels=128, kernel_size=4)
        self.conv_split4 = nn.Conv1d(in_channels=1, out_channels=128, kernel_size=4)

        self.conv_out_len = self.s_hist_len - 4 + 1
        self.conv_out_len_split4 = self.a_dim - 4 + 1

        merged_size = 128 * 2 + (128 * self.conv_out_len) * 2 + (128 * self.conv_out_len_split4)
        
        self.fc_merge1 = nn.Linear(merged_size, 128)
        self.fc_out = nn.Linear(128, 1)

    def forward(self, state_input):
        split0_in = state_input[:, 0, -1].unsqueeze(1)
        s0 = F.relu(self.fc_split0(split0_in))
        split1_in = state_input[:, 1, -1].unsqueeze(1)
        s1 = F.relu(self.fc_split1(split1_in))
        split2_in = state_input[:, 2, :].unsqueeze(1)
        s2 = F.relu(self.conv_split2(split2_in))
        s2_flat = s2.reshape(s2.size(0), -1)
        split3_in = state_input[:, 3, :].unsqueeze(1)
        s3 = F.relu(self.conv_split3(split3_in))
        s3_flat = s3.reshape(s3.size(0), -1)
        split4_in = state_input[:, 4, :self.a_dim].unsqueeze(1)
        s4 = F.relu(self.conv_split4(split4_in))
        s4_flat = s4.reshape(s4.size(0), -1)

        merged = torch.cat((s0, s1, s2_flat, s3_flat, s4_flat), dim=1)
        
        dense0 = F.relu(self.fc_merge1(merged))
        value = self.fc_out(dense0)
        return value

def compute_entropy_torch(probs):
    entropy = -torch.sum(probs * torch.log(probs + DEFAULT_ENTROPY_EPS), dim=1)
    return entropy.mean()

actor_path = './actor_pensieve.pth'
critic_path = './critic_pensieve.pth'

diff_path = '/home/zcj/package/WebRTC/yec/yec/data/diff.txt'
sender_frame_path = '/home/zcj/package/WebRTC/yec/yec/data/sender_frame.txt'

class ModelPensieve():
    def __init__(self, flag_train: bool = False):
        config = {}
        self.flag_train = flag_train

        self.state_info_dim = config.get('state_info_dim', DEFAULT_STATE_INFO_DIM)
        self.state_history_len = config.get('state_history_len', DEFAULT_STATE_HISTORY_LEN)
        self.action_dim = config.get('action_dim', DEFAULT_A_DIM)
        
        self.actor_lr = config.get('actor_lr', 0.0001)
        self.critic_lr = config.get('critic_lr', 0.001)
        self.gamma = config.get('gamma', DEFAULT_GAMMA)
        self.entropy_weight = config.get('entropy_weight', DEFAULT_ENTROPY_WEIGHT)

        self.action_bitrates_kbps = config.get('action_bitrates_kbps', DEFAULT_VIDEO_BIT_RATES_KBPS)
        self.actor_model_path = config.get('actor_path', actor_path)
        self.critic_model_path = config.get('critic_path', critic_path)
        
        self.ms_in_sec = DEFAULT_MILLISECONDS_IN_SECOND
        self.m_in_k = DEFAULT_M_IN_K
        self.rebuf_penalty_factor = config.get('rebuf_penalty_factor', DEFAULT_REBUF_PENALTY_FACTOR)
        self.smooth_penalty_factor = config.get('smooth_penalty_factor', DEFAULT_SMOOTH_PENALTY_FACTOR)
        self.buffer_norm_factor = config.get('buffer_norm_factor', DEFAULT_BUFFER_NORM_FACTOR)
        self.chunk_til_video_end_cap = config.get('chunk_til_video_end_cap', DEFAULT_CHUNK_TIL_VIDEO_END_CAP)
        self.video_chunk_len_ms = config.get('video_chunk_len_ms', 4000.0) # VIDEO_CHUNCK_LEN

        self.actor_network = ActorNetworkPytorch(self.state_info_dim, self.state_history_len, self.action_dim).to(device)
        self.critic_network = CriticNetworkPytorch(self.state_info_dim, self.state_history_len, self.action_dim).to(device)
        if self.flag_train:
            self.actor_optimizer = optim.RMSprop(self.actor_network.parameters(), lr=self.actor_lr)
            self.critic_optimizer = optim.RMSprop(self.critic_network.parameters(), lr=self.critic_lr)
        
        self._load_model()

        self.last_action_index = config.get('default_quality_index', 1)
        self.prev_to_last_action_index = config.get('default_quality_index', 1)
        self.state_history = np.zeros((self.state_info_dim, self.state_history_len))
        
        self.train_sequence_length = config.get('train_sequence_length', 1)
        self.experience_buffer = {'states': [], 'actions': [], 'rewards': [], 'next_states': [], 'dones': []}

        print(f"ModelPensieve 已初始化。训练模式: {self.flag_train}")

        self.critic_loss_history = []
        self.actor_loss_history = []

    def _get_last_line(self, file_path, default_line):
        last_line = default_line
        with open(file_path, 'rb') as file:
            temp = file.readlines()[-1].decode().strip()
            last_line = temp
            file.close()
        return last_line
    
    def _get_last_frame_size_from_sender_frame(self, default_size: int = 6000) -> int:
        with open(sender_frame_path, 'r', encoding='utf-8') as f:
            content = f.read()
        matches = list(re.finditer(r"frame_size=(\d+)", content))
        if matches:
            last_matches = matches[-1]
            last_frame_size = int(last_matches.group(1))
        else:
            print(f"Warning: 'frame_size=' not found in {sender_frame_path}")
        return last_frame_size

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
        default_buffer_size_line = 'time:87530158 diff= 45 receiver_buffer= 6'
        last_diff_line = self._get_last_line(diff_path, default_buffer_size_line)
        if last_diff_line:
            match = re.search(r"receiver_buffer=\s*(\d+)", last_diff_line)
            if match:
                try:
                    current_buffer_size = int(match.group(1))
                except ValueError:
                    print(f"Error: Could not parse receiver_buffer from diff_line: '{last_diff_line}'")
            else:
                print(f"Warning: 'receiver_buffer=' not found in last_diff_line: '{last_diff_line}'")
        
        vb_list = self._get_info(rtc_info, 'vb=') # kbps
        receiver_throughput_kbps = np.average(vb_list)
        
        last_frame_size_bytes = self._get_last_frame_size_from_sender_frame(default_size=6000)
        return current_buffer_size, receiver_throughput_kbps, last_frame_size_bytes
        
    def _parse_env_data_and_calc_reward(self, data_str: str):
        print(f"ModelPensieve Receive the data: \n{data_str}...")
        if data_str.startswith('bw'):
            rtc_info = data_str.split('\n')
            rtc_info = rtc_info[-2]
            current_buffer_size, receiver_throughput_kbps, last_frame_size_bytes = self._get_state(rtc_info)
            print(f"current_buffer_size: {current_buffer_size}, receiver_throughput_kbps: {receiver_throughput_kbps}, last_frame_size_bytes: {last_frame_size_bytes}")

        self.state_history = np.roll(self.state_history, -1, axis=1)

        last_chosen_quality_for_state = self.action_bitrates_kbps[self.last_action_index] / np.max(self.action_bitrates_kbps)
        self.state_history[0, -1] = last_chosen_quality_for_state
        
        self.state_history[1, -1] = current_buffer_size / self.buffer_norm_factor
        
        throughput_Mbpms = np.array(receiver_throughput_kbps) / 1000.0
        self.state_history[2, -1] = throughput_Mbpms # Kb/ms
        
        last_frame_trans_second = (8.0 * np.array(last_frame_size_bytes)) / (np.array(receiver_throughput_kbps) * 1000.0)
        self.state_history[3, -1] = last_frame_trans_second
        
        norm_next_sizes = np.array(self.action_bitrates_kbps) / (self.m_in_k)
        self.state_history[4, :self.action_dim] = norm_next_sizes

        bitrate_for_reward_calc_kbps = self.action_bitrates_kbps[self.last_action_index]
        quality_reward = bitrate_for_reward_calc_kbps / self.m_in_k / 2.0

        rebuffer_penalty = self.rebuf_penalty_factor * last_frame_trans_second

        prev_bitrate_for_smoothness_kbps = self.action_bitrates_kbps[self.prev_to_last_action_index]
        smoothness_penalty = self.smooth_penalty_factor * np.abs(bitrate_for_reward_calc_kbps - prev_bitrate_for_smoothness_kbps) / self.m_in_k
        
        reward = quality_reward - rebuffer_penalty - (0.5 * smoothness_penalty)
        
        return np.copy(self.state_history), reward

    def _train_step(self):
        if len(self.experience_buffer['states']) < self.train_sequence_length:
            return

        s_batch = torch.FloatTensor(np.array(self.experience_buffer['states'])).to(device)
        a_batch_indices = torch.LongTensor(self.experience_buffer['actions']).to(device) # 动作索引
        r_batch = torch.FloatTensor(self.experience_buffer['rewards']).unsqueeze(1).to(device)
        s_next_batch = torch.FloatTensor(np.array(self.experience_buffer['next_states'])).to(device)
        done_batch = torch.FloatTensor(self.experience_buffer['dones']).unsqueeze(1).to(device)

        self.critic_network.train()
        self.actor_network.train()

        target_v_values = torch.zeros_like(r_batch)
        with torch.no_grad():
            next_v_values = self.critic_network(s_next_batch)
            target_v_values = r_batch + self.gamma * next_v_values * (1.0 - done_batch)
        
        current_v_values = self.critic_network(s_batch)
        critic_loss = F.mse_loss(current_v_values, target_v_values)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        advantages = (target_v_values - current_v_values).detach()

        action_probs = self.actor_network(s_batch)
        
        dist = torch.distributions.Categorical(probs=action_probs)
        log_probs_taken = dist.log_prob(a_batch_indices)

        actor_loss_policy = - (log_probs_taken * advantages.squeeze()).mean()
        actor_loss_entropy = - self.entropy_weight * dist.entropy().mean()
        
        actor_loss = actor_loss_policy + actor_loss_entropy

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        print(f"Training step completed. Actor Loss: {actor_loss.item():.4f}, Critic Loss: {critic_loss.item():.4f}")

        self.critic_loss_history.append(critic_loss.item())
        self.actor_loss_history.append(actor_loss.item())

        self.experience_buffer = {'states': [], 'actions': [], 'rewards': [], 'next_states': [], 'dones': []}

    def plot_loss_trends(self):
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(self.critic_loss_history, label='Critic Loss')
        plt.title('Critic Loss Trend')
        plt.xlabel('Training Steps')
        plt.ylabel('Loss')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(self.actor_loss_history, label='Actor Loss')
        plt.title('Actor Loss Trend')
        plt.xlabel('Training Steps')
        plt.ylabel('Loss')
        plt.legend()

        plt.tight_layout()
        plt.savefig('pensieve_loss_trends.png')
        plt.show()

    def process_and_decide(self, data: str) -> str:
        current_state_vec, reward_for_last_action = self._parse_env_data_and_calc_reward(data)
        print(f"Reward for last action: {reward_for_last_action}")
        
        if self.flag_train:
            if hasattr(self, 'last_recorded_state_for_training') and self.last_recorded_state_for_training is not None:
                self.experience_buffer['states'].append(self.last_recorded_state_for_training)
                self.experience_buffer['actions'].append(self.last_action_index)
                self.experience_buffer['rewards'].append(reward_for_last_action)
                self.experience_buffer['next_states'].append(np.copy(current_state_vec))
                self.experience_buffer['dones'].append(float(0.0))

                if len(self.experience_buffer['states']) >= self.train_sequence_length:
                    self._train_step()
            
            self.last_recorded_state_for_training = np.copy(current_state_vec)


        self.actor_network.eval()
        self.critic_network.eval()

        with torch.no_grad():
            state_tensor = torch.FloatTensor(np.reshape(current_state_vec, (1, self.state_info_dim, self.state_history_len))).to(device)
            print(state_tensor)
            action_probs_tensor = self.actor_network(state_tensor)
            action_probs_np = action_probs_tensor.cpu().numpy()[0]
            
        if self.flag_train:
             chosen_action_index = np.random.choice(np.arange(self.action_dim), p=action_probs_np)
        else:
             chosen_action_index = np.argmax(action_probs_np)
        
        self.prev_to_last_action_index = self.last_action_index
        self.last_action_index = chosen_action_index
        
        decision_kbps = self.action_bitrates_kbps[chosen_action_index]
        decision_str = str(float(decision_kbps))
        decision_str = 'bitrate=' + decision_str
        
        return decision_str

    def _load_model(self):
        actor_fpath = self.actor_model_path
        critic_fpath = self.critic_model_path
        try:
            if os.path.exists(actor_fpath) and self.actor_network:
                self.actor_network.load_state_dict(torch.load(actor_fpath, map_location=device))
                print(f"ModelPensieve: Actor loaded from {actor_fpath}")
            if os.path.exists(critic_fpath) and self.critic_network:
                self.critic_network.load_state_dict(torch.load(critic_fpath, map_location=device))
                print(f"ModelPensieve: Critic loaded from {critic_fpath}")
        except Exception as e:
            print(f"ModelPensieve: Error loading PyTorch model: {e}")

    def save_model(self):
        if not self.flag_train:
            print("Info: Model not in training mode, skipping save.")
            return
        actor_fpath = self.actor_model_path
        critic_fpath = self.critic_model_path
        try:
            if self.actor_network:
                os.makedirs(os.path.dirname(actor_fpath), exist_ok=True)
                torch.save(self.actor_network.state_dict(), actor_fpath)
                print(f"ModelPensieve: Actor saved to {actor_fpath}")
            if self.critic_network:
                os.makedirs(os.path.dirname(critic_fpath), exist_ok=True)
                torch.save(self.critic_network.state_dict(), critic_fpath)
                print(f"ModelPensieve: Critic saved to {critic_fpath}")
            print(f"ModelPensieve: Trained model saved.")
            
        except Exception as e:
            print(f"ModelPensieve: Error saving PyTorch model: {e}")

if __name__ == '__main__':

    model = ModelPensieve(flag_train=False)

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