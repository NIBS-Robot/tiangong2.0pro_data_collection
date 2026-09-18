#!/bin/bash

# Get the absolute path of the retriever-mirror submodule
RETRIEVER_PATH=$(git submodule status | grep retriever-mirror | awk '{ print $2 }' | xargs realpath)

# Add it to PYTHONPATH and run the script
PYTHONPATH="$RETRIEVER_PATH:$PYTHONPATH" python -m robot_runtime.scripts.simple_agent
