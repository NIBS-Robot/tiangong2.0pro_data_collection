#!/usr/bin/env python3

import pyrealsense2 as rs
import cv2
import numpy as np
import sys
import time

def list_and_visualize_realsense_cameras():
    try:
        # Create a context object
        ctx = rs.context()
        
        # Get all connected devices
        devices = ctx.query_devices()
        device_list = list(devices)
        
        if len(device_list) == 0:
            print("No RealSense cameras found!")
            return
        
        print("\nConnected RealSense Cameras:")
        print("============================")
        
        # Dictionary to store pipeline and device info for each camera
        pipelines = {}
        
        # Initialize each camera
        for i, device in enumerate(device_list):
            try:
                # Get device information
                serial = device.get_info(rs.camera_info.serial_number)
                name = device.get_info(rs.camera_info.name)
                firmware = device.get_info(rs.camera_info.firmware_version)
                
                print(f"\nCamera {i+1}:")
                print(f"  Name: {name}")
                print(f"  Serial Number: {serial}")
                print(f"  Firmware Version: {firmware}")
                
                # Create pipeline for this camera
                pipeline = rs.pipeline()
                config = rs.config()
                config.enable_device(serial)
                config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
                
                # Start pipeline with a timeout
                pipeline.start(config)
                pipelines[serial] = pipeline
                
            except Exception as e:
                print(f"Error initializing camera {i+1}: {str(e)}")
                continue
            
        print("\nPress 'q' to quit visualization")
        
        # Visualization loop
        while True:
            # Dictionary to store frames from each camera
            frames = {}
            
            # Get frames from each camera with timeout handling
            for serial, pipeline in pipelines.items():
                try:
                    # Wait for frames with a shorter timeout
                    frames[serial] = pipeline.wait_for_frames(timeout_ms=1000)
                except Exception as e:
                    print(f"Timeout or error getting frame from camera {serial}: {str(e)}")
                    continue
            
            # Create a list to store all images
            images = []
            
            # Process frames from each camera
            for serial, frame in frames.items():
                try:
                    color_frame = frame.get_color_frame()
                    if not color_frame:
                        continue
                    
                    # Convert to numpy array
                    color_image = np.asanyarray(color_frame.get_data())
                    
                    # Add text with serial number
                    cv2.putText(color_image, f"Serial: {serial}", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    images.append(color_image)
                except Exception as e:
                    print(f"Error processing frame from camera {serial}: {str(e)}")
                    continue
            
            if not images:
                print("No valid frames received from any camera")
                time.sleep(0.1)  # Add a small delay to prevent CPU spinning
                continue
            
            # Create a grid of images
            rows = []
            for i in range(0, len(images), 2):
                row_images = images[i:i+2]
                # Pad the last row if needed
                if len(row_images) == 1:
                    row_images.append(np.zeros_like(row_images[0]))
                row = np.hstack(row_images)
                rows.append(row)
            
            # Stack rows vertically
            grid = np.vstack(rows)
            
            # Show the grid
            cv2.imshow('RealSense Cameras', grid)
            
            # Break loop on 'q' press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        for pipeline in pipelines.values():
            try:
                pipeline.stop()
            except Exception as e:
                print(f"Error stopping pipeline: {str(e)}")
        cv2.destroyAllWindows()
            
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    list_and_visualize_realsense_cameras() 