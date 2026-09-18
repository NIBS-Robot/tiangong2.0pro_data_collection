'''
Author: yu-jinh yjh849625800@gmail.com
Date: 2025-06-03 00:30:25
LastEditors: yu-jinh yjh849625800@gmail.com
LastEditTime: 2025-06-03 00:34:00
FilePath: \code\projects\robot_learning\robot_learning\data_collection_dora\node\teleop\streaming\livekit_streaming\test_config_reader.py
Description: 

'''

import yaml
import os

CONFIG_PATH = "config/livekit_xarm_mobile_bridge_config.yaml"

def test_config_reading():
    try:
        with open(CONFIG_PATH, 'r') as f:
            config = yaml.safe_load(f)
            
        # Find publisher and subscriber configs
        publisher_config = next(
            (item for item in config if item["id"] == "robot_livekit_publisher"), 
            None
        )
        subscriber_config = next(
            (item for item in config if item["id"] == "robot_livekit_subscriber"), 
            None
        )
        
        print("=== Configuration Test Results ===\n")
        
        # Test publisher config
        print("Publisher Configuration:")
        if publisher_config:
            print("✓ Found publisher configuration")
            inputs = publisher_config["custom"]["inputs"]
            print(f"✓ Number of inputs: {len(inputs)}")
            print("\nInput topics:")
            for topic, source in inputs.items():
                print(f"  - {topic}: {source}")
        else:
            print("✗ Publisher configuration not found!")
            
        print("\n" + "="*30 + "\n")
        
        # Test subscriber config
        print("Subscriber Configuration:")
        if subscriber_config:
            print("✓ Found subscriber configuration")
            outputs = subscriber_config["custom"]["outputs"]
            print(f"✓ Number of outputs: {len(outputs)}")
            print("\nOutput topics:")
            for topic in outputs:
                if isinstance(topic, str):
                    if topic.startswith('#'):
                        print(f"  - {topic} (commented)")
                    else:
                        print(f"  - {topic}")
        else:
            print("✗ Subscriber configuration not found!")
            
        # Test video and data topics
        if publisher_config:
            print("\n" + "="*30 + "\n")
            print("Topic Analysis:")
            video_topics = [topic for topic in inputs.keys() if topic.startswith('video_')]
            data_topics = [topic for topic in inputs.keys() if topic.startswith('data_')]
            print(f"Video topics: {len(video_topics)}")
            for topic in video_topics:
                print(f"  - {topic}")
            print(f"\nData topics: {len(data_topics)}")
            for topic in data_topics:
                print(f"  - {topic}")
            
    except FileNotFoundError:
        print(f"Error: Could not find config file at {CONFIG_PATH}")
    except yaml.YAMLError as e:
        print(f"Error: Invalid YAML format - {e}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_config_reading() 