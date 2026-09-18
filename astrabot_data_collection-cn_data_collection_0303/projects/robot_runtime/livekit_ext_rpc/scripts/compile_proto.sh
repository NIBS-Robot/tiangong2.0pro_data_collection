#!/bin/bash

# Compile protobuf files
python -m grpc_tools.protoc \
    --proto_path=proto \
    --python_out=src/livekit_ext_rpc \
    --pyi_out=src/livekit_ext_rpc \
    livekit_ext_rpc.proto

echo "Protobuf files compiled successfully"
