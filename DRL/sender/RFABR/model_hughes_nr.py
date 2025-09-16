import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
import random
from typing import Tuple, List, Dict, Any, Optional

from video_feature import module1 as m1

# VIDEO_NAME = 'BigBuckBunny'
VIDEO_NAME = 'CSGO'
# VIDEO_NAME = 'RoastDuck'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FRAME_INFO_PATH = '/home/zcj/package/WebRTC/yec/yec/data/frame_size.txt'
INPUT_SIZE = 2 + 5
HIDDEN_SIZE = 32
OUTPUT_SIZE = 1
PREFERENCE_MODEL_PATH = './video_feature/' + str(HIDDEN_SIZE) + '_model_state_dict_best.pth'
ACTOR_PATH = './actor_hughes_nr.pth'
CRITIC_PATH = './critic_hughes_nr.pth'

STATE_DIM = 5 * 6
HIDDEN_DIM = 128
ACTION_DIM = 9
ACTOR_LR = 1e-4
CRITIC_LR = 1e-3
PPO_LAMBDA = 0.95
PPO_EPOCHS = 10
PPO_EPS = 0.2
GAMMA = 0.98


REWARD_LAMBDA_MAX = 0.85
REWARD_LAMBDA_MIN = 0.5
TOTAL_STEPS = 1000

SERVER_URL = "http://localhost:6006"
SECRET_TOKEN = "678A0CF4-6357-BBEB-2DE2-AAE887AE1F76"
RES_LIST = [720, 540, 360]
FPS_LIST = [30, 25, 20]


SMALL_NUMBER = 1e-8
R_ALPHA = 0.05
R_BETA = 5
R_GAMMA = -1

def compute_advantage(gamma: float, lmbda: float, td_delta: torch.Tensor) -> torch.Tensor:
    td_delta = td_delta.detach().cpu().numpy()
    advantage_list = []
    advantage = 0.0
    for delta in td_delta[::-1]:
        advantage = gamma * lmbda * advantage + delta
        advantage_list.append(advantage)
    advantage_list.reverse()
    return torch.tensor(advantage_list, dtype=torch.float)

class PolicyNet(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int, action_dim: int):
        super(PolicyNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        return F.softmax(self.fc2(x), dim=1)

class ValueNet(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int):
        super(ValueNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        return self.fc2(x)

class PPO:
    def __init__(self, state_dim: int, hidden_dim: int, action_dim: int, actor_lr: float, critic_lr: float,
                 lmbda: float, epochs: int, eps: float, gamma: float, device: torch.device,
                 actor_path: str, critic_path: str, load_flag: bool):
        
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim).to(device)
        self.critic = ValueNet(state_dim, hidden_dim).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        
        if load_flag:
            try:
                self.actor.load_state_dict(torch.load(actor_path, map_location=device))
                print(f"Actor model loaded from {actor_path}")
            except FileNotFoundError:
                print(f"Warning: Actor model not found at {actor_path}, starting with new model.")
            try:
                self.critic.load_state_dict(torch.load(critic_path, map_location=device))
                print(f"Critic model loaded from {critic_path}")
            except FileNotFoundError:
                print(f"Warning: Critic model not found at {critic_path}, starting with new model.")
        
        self.gamma = gamma
        self.lmbda = lmbda
        self.epochs = epochs
        self.eps = eps
        self.device = device
        self.action_dim = action_dim

    def take_action(self, state: list, epsilon: float = 0.0) -> int:
        if random.random() < epsilon:
            # 以 ε 的概率随机选择动作
            return random.randint(0, self.action_dim - 1)
        else:
            # 以 1-ε 的概率选择最优动作
            state_tensor = torch.tensor([state], dtype=torch.float).to(self.device)
            with torch.no_grad():
                probs = self.actor(state_tensor)
            action_dist = Categorical(probs)
            action = action_dist.sample()
            return action.item()

    def update(self, transition_dict: dict):
        states = torch.tensor(transition_dict['states'], dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(self.device)
        rewards = torch.tensor(transition_dict['rewards'], dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'], dtype=torch.float).to(self.device)
        
        with torch.no_grad():
            td_target = rewards + self.gamma * self.critic(next_states)
            td_delta = td_target - self.critic(states)
        
        advantage = compute_advantage(self.gamma, self.lmbda, td_delta).to(self.device)
        
        with torch.no_grad():
            old_log_probs = torch.log(self.actor(states).gather(1, actions) + SMALL_NUMBER)

        for _ in range(self.epochs):
            log_probs = torch.log(self.actor(states).gather(1, actions) + SMALL_NUMBER)
            ratio = torch.exp(log_probs - old_log_probs)
            
            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1 - self.eps, 1 + self.eps) * advantage

            dist = Categorical(self.actor(states))
            entropy_loss = dist.entropy().mean()

            actor_loss = torch.mean(-torch.min(surr1, surr2)) - 0.02 * entropy_loss
            
            critic_loss = F.mse_loss(self.critic(states), td_target)
            
            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            actor_loss.backward()
            critic_loss.backward()
            self.actor_optimizer.step()
            self.critic_optimizer.step()
    
    def save(self, actor_path: str, critic_path: str):
        torch.save(self.actor.state_dict(), actor_path)
        torch.save(self.critic.state_dict(), critic_path)


def get_info(rtc_info: str, name: str) -> list:
    try:
        str_info = rtc_info.split(name)[-1].split('|')[0]
        return [int(it) for it in str_info.split(',') if it]
    except (IndexError, ValueError) as e:
        print(f"Warning: Could not parse '{name}' from RTC info. Error: {e}")
        return [0] * 5

def get_state(rtc_info: str) -> tuple:
    BW_NORM = 1000.0
    RTT_NORM = 50.0
    LOSS_NORM = 10.0
    QP_NORM = 51.0
    HEIGHT_NORM = 180.0
    FPS_NORM = 10.0

    bw_list = get_info(rtc_info, 'bw=')
    rtt_list = get_info(rtc_info, 'rtt=')
    loss_list = get_info(rtc_info, 'loss=')
    qp_list = get_info(rtc_info, 'qp=')
    vb_list = get_info(rtc_info, 'vb=')
    height_list = get_info(rtc_info, 'height=')
    fps_list = get_info(rtc_info, 'fps=')
    
    bw_list_norm = [x / BW_NORM for x in bw_list]
    rtt_list_norm = [x / RTT_NORM for x in rtt_list]
    loss_list_norm = [x / LOSS_NORM for x in loss_list]
    qp_list_norm = [x / QP_NORM for x in qp_list]
    height_list_norm = [x / HEIGHT_NORM for x in height_list]
    fps_list_norm = [x / FPS_NORM for x in fps_list]

    state = bw_list_norm + rtt_list_norm + loss_list_norm + qp_list_norm + height_list_norm + fps_list_norm
    
    avg_vb = np.mean(vb_list) if vb_list else 0
    avg_fps = np.mean(fps_list) if fps_list else 0
    avg_rtt = np.mean(rtt_list) if rtt_list else 0

    rtt_penalty = min(avg_rtt, 300)
    reward = R_ALPHA * avg_vb + R_BETA * avg_fps + R_GAMMA * rtt_penalty
    
    return state, round(reward, 4), avg_rtt, avg_vb

class ModelHughesNR():
    def __init__(self, flag_train: bool = False, flag_llm: bool = False, load_ppo_model: bool = True):
        self.flag_train = flag_train
        self.flag_llm = flag_llm
        
        self.preference_judge_model = m1.SimpleClassifier(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE)
        self.preference_judge_model.load_state_dict(torch.load(PREFERENCE_MODEL_PATH, map_location=device))
        self.preference_judge_model.to(device)
        self.preference_judge_model.eval()

        self.hughes_agent = PPO(
            state_dim=STATE_DIM,
            hidden_dim=HIDDEN_DIM,
            action_dim=ACTION_DIM,
            actor_lr=ACTOR_LR,
            critic_lr=CRITIC_LR,
            lmbda=PPO_LAMBDA,
            epochs=PPO_EPOCHS,
            eps=PPO_EPS,
            gamma=GAMMA,
            device=device,
            actor_path=ACTOR_PATH,
            critic_path=CRITIC_PATH,
            load_flag=load_ppo_model
        )

        self.ACTION_MAP = [
            (0, 0), (0, 1), (0, 2),
            (1, 0), (1, 1), (1, 2),
            (2, 0), (2, 1), (2, 2)
        ]

        self.steps = 0
        self.epsilon = 0.4 if flag_train else 0.0
        self.env_init = True
        self.transition_dict: Dict[str, List[Any]] = {'states': [], 'actions': [], 'next_states': [], 'rewards': [], 'dones': []}
        
        self.last_state: Optional[List[int]] = None
        self.last_action: Optional[int] = None
        self.last_res_index: int = 1
        self.last_fps_index: int = 0
        
        self.preference_cache: Dict[Tuple, Any] = {}
        self.preference_probs_cache: Dict[Tuple, Any] = {}

    def rl_judge_preference(self) -> float:
        last_line = self._get_last_line(FRAME_INFO_PATH)
        frame_index = int(last_line.split('index:')[-1].split(' ')[0]) % 300
        frame_height = int(last_line.split('height:')[-1].split(' ')[0])
        fps = int(last_line.split('max_fps:')[-1])
        
        features = list(m1.get_feature_no_ffmpeg(VIDEO_NAME, frame_height, fps, frame_index))
        features.extend([frame_height, fps])
        
        input_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            probability = self.preference_judge_model(input_tensor)
        
        return probability.item()

    def llm_judge_preference(self) -> float:
        last_line = self._get_last_line(FRAME_INFO_PATH)
        frame_index = int(last_line.split('index:')[-1].split(' ')[0]) % 300
        time_index = int(frame_index / 30)
        
        original_height = int(last_line.split('height:')[-1].split(' ')[0])
        original_fps = int(last_line.split('max_fps:')[-1])
        
        height = self._get_nearest_value(original_height, RES_LIST)
        fps = self._get_nearest_value(original_fps, FPS_LIST)

        cache_key = (VIDEO_NAME, time_index, height, fps)
        
        if cache_key in self.preference_probs_cache:
            print(f"[{time_index:02d}s] <- 缓存命中: {self.preference_probs_cache[cache_key]}")
            return self.preference_probs_cache[cache_key][0][1]

        if cache_key in self.preference_cache:
            print(f"[{time_index:02d}s] <- 缓存命中: {self.preference_cache[cache_key]}")
            label = self.preference_cache[cache_key][0]
            return 1.0 if label == 1 else 0.0

        predicted_labels, probs_list = self._get_preference_from_cloud(VIDEO_NAME, time_index, height, fps)

        if probs_list:
            self.preference_probs_cache[cache_key] = probs_list
            return probs_list[0][1]
        
        if predicted_labels:
            self.preference_cache[cache_key] = predicted_labels
            label = predicted_labels[0]
            return 1.0 if label == 1 else 0.0
        else:
            return 0.5

    def _judge_preference(self) -> float:
        return self.llm_judge_preference() if self.flag_llm else self.rl_judge_preference()

    def _get_action_class(self, old_res_idx: int, old_fps_idx: int, new_res_idx: int, new_fps_idx: int) -> str:
        res_change = old_res_idx - new_res_idx
        fps_change = old_fps_idx - new_fps_idx

        if res_change > fps_change:
            return "resolution"
        elif fps_change > res_change:
            return "framerate"
        else:
            return "equal"

    def process_and_decide(self, data: str) -> str:
        print(f"ModelHughes Receive data: {data[:100]}...")
        if not data.startswith('bw'):
            return ""

        rtc_info = data.strip().split('\n')[-1]
        
        p_pref_resolution = self._judge_preference()

        state, r_origin, _, _ = get_state(rtc_info)

        action = self.hughes_agent.take_action(state, self.epsilon)

        if self.flag_train and not self.env_init:

            new_res_index, new_fps_index = self.ACTION_MAP[action]
            
            action_class = self._get_action_class(self.last_res_index, self.last_fps_index, new_res_index, new_fps_index)
            
            if action_class == "resolution":
                p_x = p_pref_resolution
            elif action_class == "framerate":
                p_x = 1.0 - p_pref_resolution
            else:
                p_x = 0.5

            lambda_decay_ratio = min(self.steps / TOTAL_STEPS, 1.0)
            lambda_val = REWARD_LAMBDA_MAX - (REWARD_LAMBDA_MAX - REWARD_LAMBDA_MIN) * lambda_decay_ratio

            modulator = 2 * p_x - 1
            if r_origin >= 0:
                r_new = (1 + lambda_val * modulator) * r_origin
            else:
                r_new = (1 - lambda_val * modulator) * r_origin
            
            print(f"Reward modified: original={r_origin:.2f}, p_pref(res)={p_pref_resolution:.2f}, action_class={action_class}, p_x={p_x:.2f}, new={r_new:.2f}")

            self.transition_dict['states'].append(self.last_state)
            self.transition_dict['actions'].append(self.last_action)
            self.transition_dict['next_states'].append(state)
            self.transition_dict['rewards'].append(r_new)
            self.transition_dict['dones'].append(False)
            
            self.steps += 1
            print(f'Steps: {self.steps}, Reward: {r_new:.4f}')

            if self.flag_train and len(self.transition_dict['states']) >= 50:
                self.epsilon = max(0.4, 0.4 - 0.2 * (self.steps / TOTAL_STEPS))
                self.hughes_agent.update(self.transition_dict)
                print(f'Hughes model updated! Epsilon is now {self.epsilon:.3f}')
                self.transition_dict = {'states': [], 'actions': [], 'next_states': [], 'rewards': [], 'dones': []}
        
        current_res_index, current_fps_index = self.ACTION_MAP[action]
        decision = f"{RES_LIST[current_res_index]},{FPS_LIST[current_fps_index]}"
        print(f"Decision: action={action}, res={RES_LIST[current_res_index]}p, fps={FPS_LIST[current_fps_index]}")

        self.last_state = state
        self.last_action = action
        self.last_res_index = current_res_index
        self.last_fps_index = current_fps_index
        self.env_init = False
        
        return decision

    def save_model(self):
        if self.flag_train:
            self.hughes_agent.save(ACTOR_PATH, CRITIC_PATH)
            print('Hughes PPO model saved successfully!')
        else:
            print('Not in training mode, no model to save.')

    @staticmethod
    def _get_last_line(file_path: str) -> str:
        try:
            with open(file_path, 'rb') as f:
                f.seek(-2, 2)
                while f.read(1) != b'\n':
                    f.seek(-2, 1)
                return f.readline().decode().strip()
        except Exception:
            return 'timestamp:18563026000 index:101 width:1280 height:720 max_fps:30'

    @staticmethod
    def _get_nearest_value(value: int, value_list: List[int]) -> int:
        return min(value_list, key=lambda x: abs(x - value))

    def _get_preference_from_cloud(self, video_name: str, time_index: int, height: int, fps: int):
        headers = {"Authorization": f"Bearer {SECRET_TOKEN}", "Content-Type": "application/json"}
        payload = {"video_name": video_name, "time_index": time_index, "height": height, "fps": fps}
        try:
            response = requests.post(SERVER_URL, headers=headers, json=payload, timeout=3)
            if response.status_code == 200:
                decision = response.json()
                print(f"[{time_index:02d}s] <- 收到决策: {decision}")
                return decision.get("labels"), decision.get("probabilities")
            else:
                print(f"\033[91m[{time_index:02d}s] <- 请求失败, 状态码: {response.status_code}\033[0m")
                return None, None
        except requests.exceptions.RequestException as e:
            print(f"\033[91m[{time_index:02d}s] <- 网络连接错误: {e}\033[0m")
            return None, None

if __name__ == '__main__':
    
    print("Initializing ModelHughes in inference mode with small preference model...")
    model = ModelHughesNR(flag_train=False, flag_llm=False)
    mock_data = "bw=1498,1501,1550,1520,1533,|rtt=50,52,51,53,50,|loss=0,0,0,0,0,|qp=25,26,25,27,26,|vb=1300,1350,1320,1360,1340,|height=360,360,360,360,360,|fps=30,30,30,30,30,"
    decision = model.process_and_decide(mock_data)
    print(f"\n最终决策: 切换到 {decision}")

    mock_data_2 = "bw=800,850,820,830,810,|rtt=150,152,148,155,151,|loss=1,0,1,0,1,|qp=30,31,30,32,31,|vb=750,780,760,770,755,|height=360,360,360,360,360,|fps=25,25,25,25,25,"
    decision_2 = model.process_and_decide(mock_data_2)
    print(f"\n最终决策: 切换到 {decision_2}")