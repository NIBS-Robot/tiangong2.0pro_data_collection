use livekit::{Room, RoomOptions};
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::result::Result;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::sleep;

use clap::Parser;
use livekit_api::access_token::{AccessToken, VideoGrants};
use livekit_ext_rpc_rs::{
    error::{ErrorCode, ExtRpcError},
    ExtRpcInvocationData, ExtRpcService,
};
use log::{error, info};

#[derive(Parser)]
#[command(name = "alice")]
#[command(about = "Run Alice LiveKit RPC Server")]
struct Args {
    #[arg(long, env = "LIVEKIT_URL")]
    url: String,

    #[arg(long, env = "LIVEKIT_API_KEY")]
    api_key: String,

    #[arg(long, env = "LIVEKIT_API_SECRET")]
    api_secret: String,

    #[arg(long, default_value = "rpc-test-room")]
    room_name: String,
}

// Handler functions
fn handle_greet(
    data: ExtRpcInvocationData,
) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, ExtRpcError>> + Send>> {
    Box::pin(async move {
        info!(
            "Received greeting from {}: {:?} request id {}, timeout {}",
            data.caller_identity, data.payload, data.request_id, data.timeout_ms
        );
        let greeting = format!("Hello, {}!", data.caller_identity).into_bytes();
        Ok(greeting)
    })
}

fn handle_long(
    _data: ExtRpcInvocationData,
) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, ExtRpcError>> + Send>> {
    Box::pin(async move {
        for i in 0..5 {
            sleep(Duration::from_secs(1)).await;
            info!("LONG RPC processing... {}/5", i + 1);
        }
        Ok(b"long RPC done!".to_vec())
    })
}

fn handle_large(
    data: ExtRpcInvocationData,
) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, ExtRpcError>> + Send>> {
    Box::pin(async move {
        sleep(Duration::from_secs(1)).await;
        info!("Handled large payload size: {}", data.payload.len());

        // Save the received image
        let img_path = Path::new("examples/img_resp.png");
        tokio::fs::write(img_path, &data.payload)
            .await
            .map_err(|e| ExtRpcError::new(ErrorCode::ByteStreamError, e.to_string(), None))?;

        Ok(b"large RPC done!".to_vec())
    })
}

fn create_token(api_key: &str, api_secret: &str, room_name: &str) -> String {
    let video_grants = VideoGrants {
        room_join: true,
        room: room_name.to_string(),
        can_update_own_metadata: true,
        ..Default::default()
    };

    AccessToken::with_api_key(api_key, api_secret)
        .with_identity("alice")
        .with_name("Alice")
        .with_grants(video_grants)
        .to_jwt()
        .unwrap()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize logging
    std::env::set_var("RUST_LOG", "info");
    env_logger::init();

    let args = Args::parse();

    // Validate API credentials
    if args.api_key.is_empty() || args.api_secret.is_empty() {
        error!("API key and secret must be provided via CLI or environment variables.");
        std::process::exit(1);
    }

    info!("Starting Alice LiveKit RPC Server");
    info!("URL: {}", args.url);
    info!("Room: {}", args.room_name);

    // Create token
    let token_alice = create_token(&args.api_key, &args.api_secret, &args.room_name);

    // Create room and service
    let (room_alice, mut _rx_alice) =
        Room::connect(&args.url, &token_alice, RoomOptions::default())
            .await
            .unwrap();
    let mut rpc_alice = ExtRpcService::new();

    // Setup room
    rpc_alice.setup_room(Arc::new(room_alice));

    // Register methods
    rpc_alice.register_method("greet".to_string(), handle_greet, false);
    rpc_alice.register_method("long".to_string(), handle_long, false);
    rpc_alice.register_method("large".to_string(), handle_large, true);

    info!("Alice connected to room and registered RPC methods");

    // Check available methods
    rpc_alice.set_local_methods().await?;
    info!("Local methods set: greet, long, large");

    // Keep the server running
    info!("Alice RPC server is running. Press Ctrl+C to stop.");

    // Wait indefinitely (or until interrupted)
    tokio::signal::ctrl_c().await?;
    info!("Shutting down Alice RPC server...");

    Ok(())
}
