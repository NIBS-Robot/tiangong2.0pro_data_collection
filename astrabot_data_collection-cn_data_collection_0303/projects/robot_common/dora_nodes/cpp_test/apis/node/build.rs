use std::path::PathBuf;

fn main() {
    let bridge_files = vec![PathBuf::from("src/lib.rs")];

    // Build the CXX bridge
    let mut build = cxx_build::bridges(&bridge_files);
    build
        .flag_if_supported("-std=c++14")
        .compile("dora-node-api-cxx");

    println!("cargo:rerun-if-changed=src/lib.rs");
}
