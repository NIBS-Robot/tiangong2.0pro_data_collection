#!/bin/bash
###
 # @Author: Si-Yuan Huang siyuan.huang@astrabot.com
 # @Date: 2025-07-25 10:28:47
 # @LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
 # @LastEditTime: 2025-09-08 11:23:24
 # @FilePath: /robot_packages/scripts/release/pull_robot_data_collection.sh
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
if ! git remote get-url robot_data_collection >/dev/null 2>&1; then
    echo "Adding robot_data_collection remote..."
    git remote add robot_data_collection git@gitlab.astrabot.com:rnd/robot_data_collection.git
    echo "robot_data_collection remote added successfully."
else
    echo "robot_data_collection remote already exists, skipping..."
fi

# git fetch robot_common main
git fetch robot_data_collection main


# Press enter to continue
read -p "Press enter to continue"

echo "Pulling robot_data_collection from robot_data_collection remote..."
git subtree pull --prefix=projects/robot_data_collection robot_data_collection main

# Press enter to continue
# read -p "Press enter to continue"

# echo "Pulling robot_common from robot_common remote..."
# git subtree pull --prefix=projects/robot_common robot_common main