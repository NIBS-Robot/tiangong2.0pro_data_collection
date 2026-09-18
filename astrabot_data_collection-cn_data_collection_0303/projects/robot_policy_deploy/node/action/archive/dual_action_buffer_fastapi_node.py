'''
Author: JihaiZhao jihai518@gmail.com
Date: 2025-04-02 10:58:02
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-04-09 15:36:56
FilePath: /code/policy_learning_pipline/robot_learning/deployment/node/action/dual_action_buffer_fastapi_node.py
Description: 
Dual Action Buffer node that receives actions via FastAPI instead of directly from Dora events.
This allows separation of the policy from the robot control system, where the policy can 
run on a different machine and communicate with the robot via HTTP.
'''
import dora
import numpy as np
import pyarrow as pa
import uvicorn
import threading
import time
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import os
from bos_learning.deployment.common.action_stamped_buffer import DualActionBuffer

# Define the FastAPI app
app = FastAPI(title="Action Receiver API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allow all methods
    allow_headers=["*"],  # Allow all headers
)

# Global action buffer to be accessed by both FastAPI and Dora
action_buffer = None
last_received_action = None
action_lock = threading.Lock()  # For thread-safe access to the shared buffer

# Define the action data model
class ActionData(BaseModel):
    action: List[List[float]]  # The action array
    timestamp: Optional[float] = None  # Optional timestamp


@app.get("/")
async def root():
    return {"message": "Action Receiver API is running"}


@app.post("/actions")
async def receive_action(action_data: ActionData):
    """
    Receive an action from the policy client and update the action buffer.
    """
    global action_buffer, last_received_action
    
    try:
        # Convert action data to numpy array
        action = np.array(action_data.action)
        
        # Enhanced logging to debug action data
        print(f"[dual_action_buffer_fastapi] Received action with shape {action.shape}")
        if action.size > 0:
            print(f"[dual_action_buffer_fastapi] First few action values: {action.flatten()[:5]}...")
            print(f"[dual_action_buffer_fastapi] Action stats: min={action.min():.4f}, max={action.max():.4f}, mean={action.mean():.4f}")
        
        # Update the action buffer with thread safety
        with action_lock:
            if action_buffer:
                prev_buffer_size = len(action_buffer.action_buffer) if hasattr(action_buffer, 'action_buffer') else 0
                action_buffer.update_action(action)
                curr_buffer_size = len(action_buffer.action_buffer) if hasattr(action_buffer, 'action_buffer') else 0
                
                last_received_action = {
                    "shape": action.shape,
                    "timestamp": action_data.timestamp or time.time()
                }
                
                print(f"[dual_action_buffer_fastapi] Action with shape {action.shape} added to buffer (size: {prev_buffer_size} → {curr_buffer_size})")
                return {"status": "success", "message": f"Action with shape {action.shape} received"}
            else:
                raise HTTPException(status_code=503, detail="Action buffer not initialized")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing action: {str(e)}")


@app.get("/status")
async def get_status():
    """
    Get the current status of the action buffer.
    """
    global action_buffer, last_received_action
    
    with action_lock:
        if action_buffer:
            status = {
                "buffer_size": len(action_buffer.action_buffer) if hasattr(action_buffer, 'action_buffer') else 0,
                "replanning_needed": action_buffer.replanning_needed if hasattr(action_buffer, 'replanning_needed') else False,
                "last_received_action": last_received_action
            }
            return status
        else:
            return {"status": "not initialized"}


def run_fastapi_server(host: str = "0.0.0.0", port: int = 8001):
    """Run the FastAPI server in a separate thread"""
    uvicorn.run(app, host=host, port=port)


def main():
    global action_buffer
    
    # Get configuration from environment variables
    interpolation_num = int(os.getenv("INTERPOLATION_NUM"))
    api_host = os.getenv("API_HOST", "0.0.0.0")
    api_port = int(os.getenv("API_PORT", "8001"))
    
    # Initialize action buffer
    action_buffer = DualActionBuffer(
        interpolation_num=interpolation_num
    )
    
    # Start the FastAPI server in a background thread
    api_thread = threading.Thread(
        target=run_fastapi_server,
        args=(api_host, api_port),
        daemon=True
    )
    api_thread.start()
    print(f"[dual_action_buffer_fastapi] FastAPI server started on {api_host}:{api_port}")
    
    last_action = np.zeros((14,))
    node = dora.Node()
    rollout_toggle = False
    is_replan_trigger_sent = False
    
    print("[dual_action_buffer_fastapi] Node started, listening for events...")
    
    for event in node:
        if event["type"] == "INPUT":
            match event["id"]:
                case "rollout_toggle":
                    rollout_toggle = not rollout_toggle
                    node.send_output("recording", pa.array([rollout_toggle]))
                    print("Rolling out..." if rollout_toggle else "Stopped!")
                    
                case "action_popping_tick":
                    if rollout_toggle:
                        # Access the action buffer with thread safety
                        with action_lock:
                            action = action_buffer.pop()
                            print(f"[dual_action_buffer_fastapi] Action popped: {action}")
                            if action is None:
                                print("Action buffer is empty.")
                                action = last_action
                            else:
                                last_action = action
                                
                            # Check if replanning is needed
                            if action_buffer.replanning_needed and not is_replan_trigger_sent:
                                node.send_output("replan_trigger", pa.array([True]))
                                print("[dual_action_buffer_fastapi] Replanning trigger sent.")
                                is_replan_trigger_sent = True
                                
                        # node.send_output("action_left_exec", pa.array(action[..., :7]), metadata=metadata)
                        # node.send_output("action_right_exec", pa.array(action[..., 7:]), metadata=metadata)
                
                # Note: We no longer need the "action_pred" case as actions come through FastAPI
                
                case "stop":
                    rollout_toggle = False
                    print("[dual_action_buffer_fastapi] Stopping...")
                    break
                    
                case "reset":
                    rollout_toggle = False
                    with action_lock:
                        action_buffer.reset()
                    print("[dual_action_buffer_fastapi] Action buffer reset.")
                    
                case "replan_policy_trigger_left":
                    if event["value"][0].as_py():
                        print("[dual_action_buffer_fastapi] Replanning left arm.")
                        rollout_toggle = False
                        with action_lock:
                            action_buffer.reset()
                            
                case "replan_policy_trigger_right":
                    if event["value"][0].as_py():
                        print("[dual_action_buffer_fastapi] Replanning right arm.")
                        rollout_toggle = False
                        with action_lock:
                            action_buffer.reset()
    
    print("[dual_action_buffer_fastapi] Node stopped.")
    return


if __name__ == "__main__":
    main() 