'''
Author: Si-Yuan Huang
Date: 2025-04-10 23:13:51
LastEditors: Si-Yuan Huang
LastEditTime: 2025-04-11 02:21:36
FilePath: /code/policy_learning_pipline/robot_learning/dora_node/input/language_input_node.py
Description: 
Get continuous keyboard char input from the user and send it to the next node.
'''
import dora
import pyarrow as pa
import os
import subprocess


def main():
    node = dora.Node("language_input_node")
    tmp_language_path = "/tmp/tmp_language_input_file.txt"
    if not os.path.exists(tmp_language_path):
        # Create an empty file.
        with open(tmp_language_path, "w") as f:
            pass
    for event in node:
        if event["id"] == "stop":
            break
        elif event["type"] == "INPUT" and event["id"] == "start_typing":
            print(f"[LanguageInputNode] Start typing. {event}")
            # print("[LanguageInputNode] Start typing.")
            # Disable the keyboard control node.
            node.send_output("disable_keys", pa.array([1]))
            
            # Open the file with the default text editor
            # Using the EDITOR environment variable, or falling back to 'nano'
            editor = os.environ.get('EDITOR', 'gedit')
            try:
                print(f"Opening {tmp_language_path} with {editor}. Please edit and save the file.")
                subprocess.run([editor, tmp_language_path], check=True)
                print("Text editor closed. Processing input...")
                
                # Read the file content
                with open(tmp_language_path, "r") as f:
                    content = f.read().strip("\n")
                
                # Perform sanity check
                if not content or content == "# Enter your text here":
                    print("Warning: Empty or default content detected.")
                else:
                    print(f"Received input: {content}")
                    # Send the content as output
                    node.send_output("language_input", pa.array([content]))
                # Re-enable keyboard control
                node.send_output("disable_keys", pa.array([0]))
            except Exception as e:
                print(f"[LanguageInputNode] Error: {e}")
                node.send_output("disable_keys", pa.array([0]))
    # Remove the temporary file.
    os.remove(tmp_language_path)
    print(f"[LanguageInputNode] Removed the temporary file: {tmp_language_path}")


if __name__ == "__main__":
    main()
