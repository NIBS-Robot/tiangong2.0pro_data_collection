#!/bin/bash
###
 # @Author: Si-Yuan Huang siyuan.huang@astrabot.com
 # @Date: 2025-07-25 10:28:47
 # @LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
 # @LastEditTime: 2025-09-08 11:22:36
 # @FilePath: /robot_packages/scripts/release/pull_policy_learning.sh
 # @Description: 
 # 
### 

# Check if robot_common remote already exists
# if ! git remote get-url robot_common >/dev/null 2>&1; then
#     echo "Adding robot_common remote..."
#     git remote add robot_common git@gitlab.astrabot.com:rnd/robot_common.git
#     echo "robot_common remote added successfully."
# else
#     echo "robot_common remote already exists, skipping..."
# fi

# Check if robot_data_collection remote already exists
if ! git remote get-url policy_learning >/dev/null 2>&1; then
    echo "Adding policy_learning remote..."
    git remote add policy_learning git@gitlab.astrabot.com:rnd/policy_learning.git
    echo "policy_learning remote added successfully."
else
    echo "policy_learning remote already exists, skipping..."
fi

# git fetch robot_common main
git fetch policy_learning main


# Press enter to continue (works even if stdin is redirected)
if [ -t 0 ] || [ -n "$(tty 2>/dev/null)" ]; then
    read -r -p "Press enter to continue" < /dev/tty
else
    echo "Non-interactive mode detected; continuing in 3 seconds..."
    sleep 3
fi

echo "Pulling policy_learning from policy_learning remote..."
git subtree pull --prefix=projects/policy_learning policy_learning main

# # Press enter to continue
# read -p "Press enter to continue"

# echo "Pulling robot_common from robot_common remote..."
# git subtree pull --prefix=projects/robot_common robot_common main