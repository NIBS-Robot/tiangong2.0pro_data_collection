import sys
import pyzed.sl as sl
from signal import signal, SIGINT
# import argparse
import json
from datetime import datetime
zed_cam = sl.Camera()

#Handler to deal with CTRL+C properly
def handler(signal_received, frame):
    zed_cam.disable_recording()
    zed_cam.close()
    sys.exit(0)

signal(SIGINT, handler)

param_dict = {}
param_dict['H264'] = sl.SVO_COMPRESSION_MODE.H264
param_dict['H265'] = sl.SVO_COMPRESSION_MODE.H265
param_dict['HD720'] = sl.RESOLUTION.HD720


def main(cfg):
    # TODO: add external camera support

    # Set configuration parameters for the zed
    init = sl.InitParameters()
    # This parameter can be used to record SVO in camera FPS even if the grab loop is running at a lower FPS (due to compute for ex.)
    init.async_image_retrieval = False
    init.camera_resolution = param_dict[cfg['zed']['resolution']]
    init.camera_fps = cfg['zed']['fps']
    status = zed_cam.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        print("Camera Open", status, "Exit program.")
        exit(1)
    # Enable recording with the filename specified in argument
    recordingParameters = sl.RecordingParameters()
    recordingParameters.compression_mode = param_dict[cfg['compression_mode']]
    recordingParameters.bitrate = cfg['bitrate']
    recordingParameters.video_filename = cfg['output_dir'] + '/' + datetime.now().strftime("%Y%m%d_%H%M%S") + '.svo2'
    err = zed_cam.enable_recording(recordingParameters)
    if err != sl.ERROR_CODE.SUCCESS:
        print("Recording zed : ", err)
        exit(1)

    runtime = sl.RuntimeParameters()
    # Start recording SVO, stop with Ctrl-C command
    print("SVO is Recording, use Ctrl-C to stop.")
    frames_recorded = 0

    while True:
        # Check that a new image is successfully acquired
        if zed_cam.grab(runtime) == sl.ERROR_CODE.SUCCESS:
            frames_recorded += 1
            print("Frame count: " + str(frames_recorded), end="\r")

if __name__ == "__main__":
    # parser = argparse.ArgumentParser()
    # parser.add_argument('--output_svo_file', type=str, help='Path to the SVO file that will be written', required= True)
    # opt = parser.parse_args()
    # if not opt.output_svo_file.endswith(".svo") and not opt.output_svo_file.endswith(".svo2"): 
    #     print("--output_svo_file parameter should be a .svo file but is not : ",opt.output_svo_file,"Exit program.")
    #     exit()
    with open('record.json', 'r') as f:
        cfg = json.load(f)
    main(cfg)