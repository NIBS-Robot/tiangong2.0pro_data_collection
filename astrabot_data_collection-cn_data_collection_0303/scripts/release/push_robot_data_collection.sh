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
if ! git remote get-url robot_data_collection >/dev/null 2>&1; then
    echo "Adding robot_data_collection remote..."
    git remote add robot_data_collection git@gitlab.astrabot.com:rnd/robot_data_collection.git
    echo "robot_data_collection remote added successfully."
else
    echo "robot_data_collection remote already exists, skipping..."
fi

echo "Pushing to robot_data_collection git@gitlab.astrabot.com:rnd/robot_data_collection.git main"

# Press enter to continue
read -p "Press enter to continue"

git subtree push --prefix=projects/robot_data_collection robot_data_collection main

# End of script
echo "Script completed successfully."

echo "Pushing to robot_common git@gitlab.astrabot.com:rnd/robot_common.git main"

# Press enter to continue
read -p "Press enter to continue"

git subtree push --prefix=projects/robot_common robot_common main

# End of script
echo "Script completed successfully."