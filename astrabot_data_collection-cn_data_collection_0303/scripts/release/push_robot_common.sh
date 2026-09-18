#!/bin/bash
###
 # @Author: Si-Yuan Huang siyuan.huang@astrabot.com
 # @Date: 2025-07-25 10:32:04
 # @LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
 # @LastEditTime: 2025-07-25 10:33:48
 # @FilePath: /main_repo/scripts/release/push_robot_common.sh
 # @Description: 
 # 
### 

# Check if robot_common remote already exists
if ! git remote get-url robot_common >/dev/null 2>&1; then
    echo "Adding robot_common remote..."
    git remote add robot_common git@gitlab.astrabot.com:rnd/robot_common.git
    echo "robot_common remote added successfully."
else
    echo "robot_common remote already exists, skipping..."
fi

# git fetch robot_common main

# Print pushing to <name> <url> <branch>
echo "Pushing to robot_common git@gitlab.astrabot.com:rnd/robot_common.git main"

# Press enter to continue
read -p "Press enter to continue"

git subtree push --prefix=projects/robot_common robot_common main

# End of script
echo "Script completed successfully."