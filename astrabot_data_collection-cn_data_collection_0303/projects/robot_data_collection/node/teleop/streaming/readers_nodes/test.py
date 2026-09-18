from scipy.io import wavfile

def check_channels_scipy(wav_path):
    sample_rate, data = wavfile.read(wav_path)
    channels = 1 if len(data.shape) == 1 else data.shape[1]
    print(f"通道数: {channels}")
    print(f"采样率: {sample_rate}")
    print(f"总帧数: {len(data)}")
    print(f"时长: {len(data) / sample_rate:.2f} 秒")
    return channels

wav_path = "/home/hsy/temp_code/code/policy_learning_pipline/robot_learning/data_collection_dora/graph/test_graph/received_audio_20250304_195516_16k_mono.wav"
# wav_path = "/home/hsy/asr_example_zh.wav"
check_channels_scipy(wav_path)