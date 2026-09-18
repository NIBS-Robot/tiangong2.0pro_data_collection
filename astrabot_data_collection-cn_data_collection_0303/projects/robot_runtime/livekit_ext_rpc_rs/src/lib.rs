pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod rpc_proto {
    include!(concat!(env!("OUT_DIR"), "/livekit.ext.rpc.rs"));
}

pub mod core;
pub mod error;
pub mod handler;
pub mod utils;

pub use core::ExtRpcService;
pub use handler::ExtRpcInvocationData;
