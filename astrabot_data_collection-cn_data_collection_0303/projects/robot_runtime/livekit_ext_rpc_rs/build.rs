use std::io::Result;
fn main() -> Result<()> {
    let protoc = protoc_bin_vendored::protoc_bin_path().unwrap();
    std::env::set_var("PROTOC", protoc);
    prost_build::compile_protos(&["proto/livekit_ext_rpc.proto"], &["proto/"])?;
    Ok(())
}
