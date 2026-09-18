from scipy.io import wavfile
from scipy import signal
import numpy as np

def downsample_wav_scipy(input_path, output_path, target_sr=16000):
    """
    Downsample a WAV file using scipy and convert to mono if stereo
    
    Args:
        input_path: Path to input WAV file
        output_path: Path to save downsampled WAV file
        target_sr: Target sampling rate (default 16000Hz)
    """
    # Read the wav file
    sr, data = wavfile.read(input_path)
    
    # Convert to mono if stereo
    if len(data.shape) > 1:
        print(f"Converting from {data.shape[1]} channels to mono")
        data = np.mean(data, axis=1)
    
    # Calculate resampling factor
    resampling_factor = target_sr / sr
    
    # Resample the audio
    number_of_samples = round(len(data) * resampling_factor)
    data_resampled = signal.resample(data, number_of_samples)
    
    # Save the downsampled audio
    wavfile.write(output_path, target_sr, data_resampled.astype(data.dtype))
    
    print(f"Original sample rate: {sr}Hz")
    print(f"New sample rate: {target_sr}Hz")
    print(f"Saved downsampled mono audio to: {output_path}")

if __name__ == "__main__":
    input_file = "/home/hsy/temp_code/code/policy_learning_pipline/robot_learning/data_collection_dora/graph/test_graph/received_audio_20250304_195516.wav"
    output_file = "/home/hsy/temp_code/code/policy_learning_pipline/robot_learning/data_collection_dora/graph/test_graph/received_audio_20250304_195516_16k_mono.wav"
    
    downsample_wav_scipy(input_file, output_file)
