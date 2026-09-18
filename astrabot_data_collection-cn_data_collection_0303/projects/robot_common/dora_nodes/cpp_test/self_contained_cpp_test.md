# Self-Contained C++ Test with Dora

This guide explains how to create a self-contained C++ test using Dora's node API.

maintainer: zhexin.shen

## Project Structure
cpp_test/
├── Cargo.toml
├── run.rs
├── dataflow.yml
├── node-c-api/
│ └── main.cc
├── node-rust-api/
│ └── main.cc
└── build/
├── dora-node-api.h
└── node-bridge.cc


## Setup Steps

### 1.Build the project
```bash
cd cpp_test
cargo build
```

### 2.Run the project
```bash
cargo run
```