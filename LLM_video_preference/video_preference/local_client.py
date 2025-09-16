# local_client_example.py

import requests
import json
import time
import random

# --- 1. 配置 ---
SERVER_URL = "http://127.0.0.1:6006"

# 与 run_plm.py 中设置的 SECRET_TOKEN 完全一致
SECRET_TOKEN = "678A0CF4-6357-BBEB-2DE2-AAE887AE1F76"

# --- 2. 模拟的视频信息 ---
SIMULATED_VIDEO_INFO = {
    "name": "BigBuckBunny",
    "height": 540,
    "fps": 25,
    "duration_seconds": 10
}


def get_preference_from_cloud(video_name: str, time_index: int, height: int, fps: int):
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
        response = requests.post(SERVER_URL, headers=headers, json=payload, timeout=10)

        if response.status_code == 200:
            
            decision = response.json()
            print(f"[{time_index:02d}s] <- 收到决策: {decision}")
            if 'probabilities' in decision:
                print("  概率分布:")
                for i, prob in enumerate(decision['probabilities']):
                    fps_prob = prob[0]
                    res_prob = prob[1]
                    print(f"    第{i+1}秒: fps概率={fps_prob:.2%}, res概率={res_prob:.2%}")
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


def simulate_video_playback():
    print("--- 开始模拟本地视频播放客户端 ---")
    print(f"目标服务器: {SERVER_URL}")
    print(f"模拟视频: {SIMULATED_VIDEO_INFO['name']} ({SIMULATED_VIDEO_INFO['height']}p, {SIMULATED_VIDEO_INFO['fps']}fps)")
    print("-" * 35)

    start_time = 3
    for current_second in range(start_time, SIMULATED_VIDEO_INFO["duration_seconds"]):
        predicted_labels = get_preference_from_cloud(
            video_name=SIMULATED_VIDEO_INFO["name"],
            time_index=current_second,
            height=SIMULATED_VIDEO_INFO["height"],
            fps=SIMULATED_VIDEO_INFO["fps"]
        )

        if predicted_labels:
            print(f"决策应用: 未来3秒的偏好为 [1 = 分辨率, 0 = 帧率] -> {predicted_labels}")
        else:
            print("决策失败，可能采用默认策略")

        # 等待1秒，模拟视频播放到下一秒
        time.sleep(1)
    
    print("\n--- 模拟播放结束 ---")


if __name__ == "__main__":
    simulate_video_playback()