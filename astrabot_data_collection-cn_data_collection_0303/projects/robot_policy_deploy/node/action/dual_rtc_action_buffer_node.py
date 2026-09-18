"""
Author: Siyuan Huang
Date: 2025-06-30 19:23:07
LastEditors: Siyuan Huang
LastEditTime: 2025-06-30 19:24:18
FilePath: /code/projects/robot_learning/robot_learning/deployment/node/action/dual_rtc_action_buffer_node.py
Description:
"""

import dora
import numpy as np
import pyarrow as pa
from robot_policy_deploy.common.action.action_stamped_buffer import (
    RTCDualBuffer,
)
from robot_common.data_transform_fn import (
    ActionConversionTransform,
    RotationRepr,
)
from robot_common.utils.transform_util import Transform
import os


def main():
    sample_fps = float(os.getenv("SAMPLE_FPS"))
    control_fps = float(os.getenv("CONTROL_FPS"))
    d = int(os.getenv("D"))
    s = int(os.getenv("S"))
    update_delay = bool(os.getenv("UPDATE_DELAY"))
    max_delay_queue_length = int(os.getenv("MAX_DELAY_QUEUE_LENGTH"))
    interpolate_safe_redundancy = int(os.getenv("INTERPOLATE_SAFE_REDUNDANCY"))

    action_buffer = RTCDualBuffer(
        sample_fps=sample_fps,
        control_fps=control_fps,
        d=d,
        s=s,
        update_delay=update_delay,
        max_delay_queue_length=max_delay_queue_length,
        interpolate_safe_redundancy=interpolate_safe_redundancy,
    )

    last_action = np.zeros((14,))
    node = dora.Node()
    rollout_toggle = False
    is_replan_trigger_sent = False

    pose_conversion_transform = ActionConversionTransform(
        # Conversion from repr to repr.
        from_repr=RotationRepr.EULER,
        to_repr=RotationRepr.ROTATION_6D,
        # Conversion kwargs.
        from_kwargs={"seq": "ZYX", "degrees": False, "euler_in_rpy": True},
    )

    for event in node:
        if event["type"] == "INPUT":
            match event["id"]:
                case "rollout_toggle":
                    rollout_toggle = not rollout_toggle
                    # node.send_output("recording", pa.array([rollout_toggle]))
                    print("Rolling out..." if rollout_toggle else "Stopped!")
                case "action_popping_tick":
                    if rollout_toggle:
                        action = action_buffer.pop()
                        if action is None:
                            # print("Action buffer is empty.")
                            action = last_action
                            is_valid = False
                        else:
                            is_valid = True
                            last_action = action
                        metadata = {"is_valid": is_valid}
                        (
                            replanning_needed,
                            past_action_chunk_left,
                            past_action_chunk_right,
                            inference_delay,
                        ) = action_buffer.replanning_needed

                        # if replanning_needed and not is_replan_trigger_sent:
                        #     # ensure that the replanning trigger is sent only once
                        #     node.send_output("replan_trigger", pa.array([True]))
                        #     # node.send_output("inference_delay", pa.array([inference_delay]))
                        #     if past_action_chunk_left is not None and past_action_chunk_right is not None:
                        #         # Convert to 6D rotation representation
                        #         past_action_chunk_left = pose_conversion_transform(past_action_chunk_left)
                        #         past_action_chunk_right = pose_conversion_transform(past_action_chunk_right)
                        #         past_action_chunk = np.concatenate(
                        #             [past_action_chunk_left,
                        #              past_action_chunk_right],
                        #             axis=-1
                        #         )  # Should be (H-c, 20)

                        if replanning_needed and not is_replan_trigger_sent:
                            # ensure that the replanning trigger is sent only once
                            node.send_output("replan_trigger", pa.array([True]))
                            # node.send_output("inference_delay", pa.array([inference_delay]))
                            if (
                                past_action_chunk_left is not None
                                and past_action_chunk_right is not None
                            ):
                                past_action_chunk_left = pose_conversion_transform(
                                    past_action_chunk_left
                                )
                                past_action_chunk_right = pose_conversion_transform(
                                    past_action_chunk_right
                                )
                                base_pose_left = past_action_chunk_left[0, :9]
                                base_pose_left_tf = Transform.from_rep(
                                    base_pose_left, from_rep="rotation_6d"
                                )
                                base_pose_right = past_action_chunk_right[0, :9]
                                base_pose_right_tf = Transform.from_rep(
                                    base_pose_right, from_rep="rotation_6d"
                                )

                                pose_left_tf = Transform.from_rep(
                                    past_action_chunk_left[..., :9],
                                    from_rep="rotation_6d",
                                )
                                pose_right_tf = Transform.from_rep(
                                    past_action_chunk_right[..., :9],
                                    from_rep="rotation_6d",
                                )

                                pose_left_tf = pose_left_tf.to_relative(
                                    base_pose_left_tf
                                )
                                pose_right_tf = pose_right_tf.to_relative(
                                    base_pose_right_tf
                                )
                                target_pose_left = pose_left_tf.to_rep(
                                    "rotation_6d",
                                    seq="ZYX",
                                    degrees=False,
                                    euler_in_rpy=True,
                                )
                                target_pose_right = pose_right_tf.to_rep(
                                    "rotation_6d",
                                    seq="ZYX",
                                    degrees=False,
                                    euler_in_rpy=True,
                                )
                                print(
                                    f"target_pose_left shape: {target_pose_left.shape}"
                                )
                                print(
                                    f"target_pose_right shape: {target_pose_right.shape}"
                                )
                                past_action_chunk = np.hstack(
                                    [
                                        target_pose_left,
                                        past_action_chunk_left[..., -1:],
                                        target_pose_right,
                                        past_action_chunk_right[..., -1:],
                                    ]
                                )
                                print(
                                    f"past_action_chunk shape: {past_action_chunk.shape}"
                                )
                                node.send_output(
                                    "past_action_chunk",
                                    pa.array(past_action_chunk.ravel()),
                                    metadata={
                                        "d": inference_delay,
                                        "shape": past_action_chunk.shape,
                                    },
                                )
                                is_replan_trigger_sent = True

                        elif not replanning_needed and is_replan_trigger_sent:
                            # ensure that the replanning trigger is not sent if replanning is not needed
                            is_replan_trigger_sent = False
                        node.send_output(
                            "action_left_exec",
                            pa.array(action[..., :7]),
                            metadata=metadata,
                        )
                        node.send_output(
                            "action_right_exec",
                            pa.array(action[..., 7:]),
                            metadata=metadata,
                        )
                        # print("!!Action left exec: ", action[..., :7])
                        # print("!!Action right exec: ", action[..., 7:])
                case "action_pred":
                    # print("!!Updating action buffer...")
                    action_step = event["metadata"]["action_step"]
                    # action_step = 25
                    action_pred = event["value"].to_numpy().reshape(action_step, -1)
                    action_buffer.update_action(action_pred)
                    # assert not action_buffer.replanning_needed
                    # print("!!Action buffer updated: ", len(action_buffer.action_buffer))
                    # is_replan_trigger_sent = False
                case "stop_rollout":
                    rollout_toggle = False
                case "start_rollout":
                    rollout_toggle = True
                case "reset":
                    rollout_toggle = False
                    action_buffer.reset()
                    print("!!Reset action buffer.")
                # case "replan_policy_trigger_left":
                #     if event["value"][0].as_py():
                #         print("!!Replanning left arm.")
                #         rollout_toggle = False
                #         action_buffer.reset()
                # case "replan_policy_trigger_right":
                #     if event["value"][0].as_py():
                #         print("!!Replanning right arm.")
                #         rollout_toggle = False
                #         action_buffer.reset()
                case "stop":
                    break
    return


if __name__ == "__main__":
    main()
