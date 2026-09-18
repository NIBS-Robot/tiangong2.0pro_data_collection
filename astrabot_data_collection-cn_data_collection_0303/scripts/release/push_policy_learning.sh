#!/bin/bash

# Check if robot_common remote already exists
if ! git remote get-url robot_common >/dev/null 2>&1; then
    echo "Adding robot_common remote..."
    git remote add robot_common git@gitlab.astrabot.com:rnd/robot_common.git
    echo "robot_common remote added successfully."
else
    echo "robot_common remote already exists, skipping..."
fi

# Check if policy_learning remote already exists
if ! git remote get-url policy_learning >/dev/null 2>&1; then
    echo "Adding policy_learning remote..."
    git remote add policy_learning git@gitlab.astrabot.com:rnd/policy_learning.git
    echo "policy_learning remote added successfully."
else
    echo "policy_learning remote already exists, skipping..."
fi

echo "Pushing to policy_learning git@gitlab.astrabot.com:rnd/policy_learning.git main"

# Press enter to continue
read -p "Press enter to continue"

git subtree push --prefix=projects/policy_learning policy_learning main

# End of script
echo "Script completed successfully."

echo "Pushing to robot_common git@gitlab.astrabot.com:rnd/robot_common.git main"

# Press enter to continue
read -p "Press enter to continue"

git subtree push --prefix=projects/robot_common robot_common main

# End of script
echo "Script completed successfully."