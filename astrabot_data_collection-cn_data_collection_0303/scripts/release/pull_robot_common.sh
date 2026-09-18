#!/bin/bash
###
 # @Author: Si-Yuan Huang siyuan.huang@astrabot.com
 # @Date: 2025-07-25 10:32:04
 # @LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
 # @LastEditTime: 2025-07-25 10:32:57
 # @FilePath: /main_repo/scripts/release/sync_robot_common.sh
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
git fetch robot_common main

git subtree pull --prefix=projects/robot_common robot_common main

