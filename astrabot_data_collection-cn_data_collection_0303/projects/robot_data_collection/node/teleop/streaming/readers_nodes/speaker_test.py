'''
Author: jinhong.yu yjh849625800@gmail.com
Date: 2025-02-28 16:23:58
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-03-16 20:22:12
FilePath: /code/policy_learning_pipline/robot_learning/data_collection_dora/node/teleop/streaming/readers_nodes/speaker_test.py
Description: 

'''
import numpy as np
import sounddevice as sd

# 生成一个1秒的440 Hz正弦波（A4音符）
duration = 1.0  # 持续时间为1秒
frequency = 440.0  # 频率为440 Hz
sample_rate = 48000  # 采样率为48000 Hz

# 生成时间轴
t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

# 生成正弦波
audio_data = 0.5 * np.sin(2 * np.pi * frequency * t)

# 播放音频
sd.play(audio_data, samplerate=sample_rate)
sd.wait()  # 等待音频播放完成


# 生成一个1秒的440 Hz正弦波（A4音符）
duration = 1.0  # 持续时间为1秒
frequency = 440.0  # 频率为440 Hz
sample_rate = 48000  # 采样率为48000 Hz

# 生成时间轴
t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

# 生成正弦波
audio_data = 0.5 * np.sin(2 * np.pi * frequency * t)

# 创建左右声道交替的音频数据
left_channel = np.copy(audio_data)
right_channel = np.zeros_like(audio_data)

# 每隔0.1秒切换声道
switch_interval = int(sample_rate * 0.1)
for i in range(0, len(audio_data), switch_interval * 2):
    left_channel[i:i + switch_interval] = audio_data[i:i + switch_interval]
    right_channel[i + switch_interval:i + switch_interval * 2] = audio_data[i + switch_interval:i + switch_interval * 2]

# 组合成双通道音频数据
stereo_audio_data = np.stack((left_channel, right_channel), axis=-1)

# 播放音频
sd.play(stereo_audio_data, samplerate=sample_rate)
sd.wait()  # 等待音频播放完成