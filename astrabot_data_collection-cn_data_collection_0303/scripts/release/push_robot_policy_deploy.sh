#!/bin/bash

# Check if robot_common remote already exists
if ! git remote get-url robot_common >/dev/null 2>&1; then
    echo "Adding robot_common remote..."
    git remote add robot_common git@gitlab.astrabot.com:rnd/robot_common.git
    echo "robot_common remote added successfully."
else
    echo "robot_common remote already exists, skipping..."
fi

# Check if robot_data_collection remote already exists
if ! git remote get-url robot_policy_deploy >/dev/null 2>&1; then
    echo "Adding robot_policy_deploy remote..."
    git remote add robot_policy_deploy git@gitlab.astrabot.com:rnd/robot_policy_deploy.git
    echo "robot_policy_deploy remote added successfully."
else
    echo "robot_policy_deploy remote already exists, skipping..."
fi

echo "Pushing to robot_policy_deploy git@gitlab.astrabot.com:rnd/robot_policy_deploy.git main"

# Press enter to continue
read -p "Press enter to continue"

git subtree push --prefix=projects/robot_policy_deploy robot_policy_deploy main

# End of script
echo "Script completed successfully."

echo "Pushing to robot_common git@gitlab.astrabot.com:rnd/robot_common.git main"

# Press enter to continue
read -p "Press enter to continue"

git subtree push --prefix=projects/robot_common robot_common main

# End of script
echo "Script completed successfully."