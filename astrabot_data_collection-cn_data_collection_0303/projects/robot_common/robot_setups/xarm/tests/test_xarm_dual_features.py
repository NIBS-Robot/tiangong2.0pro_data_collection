from robot_common.robot_setups.xarm.xarm_setup_configs import XarmDualSetupConfig


if __name__ == "__main__":
    cfg = XarmDualSetupConfig(
        ignore_feature_keys=[
            "observation_images_left_eye",
            "observation_images_chest",
            "observation_states_ee_pose_left",
            "observation_states_ee_pose_right",
        ]
    )
    print(cfg.sensor_features)
    observation_features, action_features = cfg.policy_features
    print(observation_features)
    print(action_features)

    print("state_composition: ", observation_features["observation_states"])