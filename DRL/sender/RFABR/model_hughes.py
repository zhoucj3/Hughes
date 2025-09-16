import requests
import json
import torch
from video_feature import module1 as m1
import module2 as m2

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

input_size = 2 + 5
hidden_size = 32
output_size = 1
best_model_name = './video_feature/'+ str(hidden_size) + '_model_state_dict_best.pth'
video_name = 'BigBuckBunny'
frame_info = '/home/zcj/package/WebRTC/yec/yec/data/frame_size.txt'

state_dim = 5 * 6
hidden_dim = 128
action_dim = 5
actor_lr = 1e-4
critic_lr = 1e-3
lmbda = 0.95
epochs = 10
eps = 0.2
gamma = 0.98

actor_path = './actor_hughes.pth'
critic_path = './critic_hughes.pth'
env_init = True
load_flag = True
init_steps = 1000
epsilon = 0.2
steps = 1
transition_dict = {'states': [], 'actions': [], 'next_states': [], 'rewards': []}
last_state = None
last_action = None

res_list = [720, 540, 360]
fps_list = [30, 25, 20]
res_index = 1
fps_index = 0

SERVER_URL = "http://localhost:6006"
SECRET_TOKEN = "678A0CF4-6357-BBEB-2DE2-AAE887AE1F76"

def get_last_line(file_path):
    last_line = 'timestamp:18563026000 index:101 width:1280 height:720 max_fps:30'
    with open(file_path, 'rb') as file:
        temp = file.readlines()[-1].decode().strip()
        last_line = temp
        file.close()
    return last_line

def get_nearest_value(value, value_list):
    return min(value_list, key=lambda x: abs(x - value))


class ModelHughes():
    def __init__(self, flag_train: bool = False, flag_llm: bool = False):
        self.flag_train = flag_train
        self.flag_llm = flag_llm
        self.preference_judge_model = m1.SimpleClassifier(input_size, hidden_size, output_size)
        self.preference_judge_model.load_state_dict(torch.load(best_model_name, map_location=torch.device('cpu')))
        self.hughes_agent = m2.PPO(state_dim, hidden_dim, action_dim, actor_lr, critic_lr, lmbda,
            epochs, eps, gamma, device, load_flag)
    
    def rl_judge_preference(self):
        last_line = get_last_line(frame_info)
        frame_index = int(last_line.split('index:')[-1].split(' ')[0])
        frame_index = frame_index % 300
        frame_height = int(last_line.split('height:')[-1].split(' ')[0])
        fps = int(last_line.split('max_fps:')[-1])
        input = m1.get_feature_no_ffmpeg(video_name, frame_height, fps, frame_index)
        input = list(input)
        input.append(frame_height)
        input.append(fps)
        input =  torch.tensor(input, dtype=torch.float32)
        output = self.preference_judge_model(input)
        predict_value = (int)(output >= 0.500) # 1 = resolution, 0 = fps
        return predict_value
    
    def get_preference_from_cloud(self, video_name: str, time_index: int, height: int, fps: int):
        headers = {
            "Authorization": f"Bearer {SECRET_TOKEN}",
            "Content-Type": "application/json"
        }

        payload = {
            "video_name": video_name,
            "time_index": time_index,
            "height": height,
            "fps": fps
        }

        try:
            response = requests.post(SERVER_URL, headers=headers, json=payload, timeout=3)

            if response.status_code == 200:
                decision = response.json()
                print(f"[{time_index:02d}s] <- 收到决策: {decision}")
                return decision.get("labels")
            else:
                print(f"\033[91m[{time_index:02d}s] <- 请求失败，状态码: {response.status_code}\033[0m")
                try:
                    error_info = response.json()
                    print(f"\033[91m  -> 错误详情: {error_info.get('error')}\033[0m")
                except json.JSONDecodeError:
                    print(f"\033[91m  -> 无法解析服务器的错误响应。\033[0m")
                return None

        except requests.exceptions.RequestException as e:
            print(f"\033[91m[{time_index:02d}s] <- 网络连接错误: {e}\033[0m")
            return None
    
    def llm_judge_preference(self):
        global video_name, res_list, fps_list
        last_line = get_last_line(frame_info)
        frame_index = int(last_line.split('index:')[-1].split(' ')[0])
        frame_index = frame_index % 300

        local_video_name = video_name
        time_index = int (frame_index / 30)
        original_height = int(last_line.split('height:')[-1].split(' ')[0])
        original_fps = int(last_line.split('max_fps:')[-1])

        height = get_nearest_value(original_height, res_list)
        fps = get_nearest_value(original_fps, fps_list)

        if not hasattr(self, 'preference_cache'):
            self.preference_cache = {}
        
        cache_key = (video_name, time_index, height, fps)
        if cache_key in self.preference_cache:
            print(f"[{time_index:02d}s] <- 缓存命中: {self.preference_cache[cache_key]}")
            return self.preference_cache[cache_key][0]

        predicted_labels = self.get_preference_from_cloud(
            video_name=local_video_name,
            time_index=time_index,
            height=height,
            fps=fps
        )
        
        if predicted_labels is not None:
            self.preference_cache[cache_key] = predicted_labels
            return predicted_labels[0]
        else:
            return 1
    
    def _judge_preference(self):
        if self.flag_llm:
            return self.llm_judge_preference()
        else:
            return self.rl_judge_preference()

    def process_and_decide(self, data: str) -> str:
        global env_init, res_index, fps_index, transition_dict, last_state, last_action, steps, epsilon
        print(f"ModelHughes Receive the data: {data}...")
        if data.startswith('bw'):
            rtc_info = data.split('\n')
            rtc_info = rtc_info[-2]
            module1_res = self._judge_preference()
            state, reward, avg_rtt, avg_vb = m2.get_state(rtc_info)
            if env_init == False:
                transition_dict['states'].append(last_state)
                transition_dict['actions'].append(last_action)
                transition_dict['next_states'].append(state)
                transition_dict['rewards'].append(reward)
                print('reward=', reward)
                steps += 1
                print('steps=', steps)
                if steps % 50 == 0 and self.flag_train == True:
                    epsilon = max(0, 0.2 - 0.2 * steps / init_steps)
                    self.hughes_agent.update(transition_dict)
                    print('hughes_model update!')
                    transition_dict = {'states': [], 'actions': [], 'next_states': [], 'rewards': []}
            if self.flag_train == False:
                epsilon = 0
            action = self.hughes_agent.take_action(state, epsilon)
            action = m2.rttvb_change_action(action, avg_rtt, avg_vb)
            res_index, fps_index = m2.apply_dec(module1_res, res_index, fps_index, action)
            decision = str(res_list[res_index]) + ',' + str(fps_list[fps_index])
            last_state = state
            last_action = action
            env_init = False
            return str(decision)
        return ""

    def save_model(self):
        if self.flag_train:
            torch.save(self.hughes_agent.actor.state_dict(), actor_path)
            torch.save(self.hughes_agent.critic.state_dict(), critic_path)
            print('hughes_model save ok!')
        else:
            print('No need to save model')

if __name__ == '__main__':
    model = ModelHughes(flag_train=False, flag_llm=False)
    label = model.llm_judge_preference()
    print(f'Label: {label}')