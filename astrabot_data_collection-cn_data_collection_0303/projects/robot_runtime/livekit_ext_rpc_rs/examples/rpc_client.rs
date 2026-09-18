use livekit::{Room, RoomOptions};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;
use tokio::time::sleep;

use clap::Parser;
use livekit_api::access_token::{AccessToken, VideoGrants};
use livekit_ext_rpc_rs::{
    error::{ErrorCode, ExtRpcError},
    ExtRpcService,
};
use log::{error, info};
use std::collections::HashSet;

#[derive(Parser)]
#[command(name = "bob")]
#[command(about = "Run Bob LiveKit RPC Client")]
struct Args {
    #[arg(long, env = "LIVEKIT_URL")]
    url: String,

    #[arg(long, env = "LIVEKIT_API_KEY")]
    api_key: String,

    #[arg(long, env = "LIVEKIT_API_SECRET")]
    api_secret: String,

    #[arg(long, default_value = "rpc-test-room")]
    room_name: String,

    #[arg(long, default_value = "greet,long,large,timeout")]
    tasks: String,
}

fn create_token(api_key: &str, api_secret: &str, room_name: &str) -> String {
    let video_grants = VideoGrants {
        room_join: true,
        room: room_name.to_string(),
        can_update_own_metadata: true,
        ..Default::default()
    };

    AccessToken::with_api_key(api_key, api_secret)
        .with_identity("bob")
        .with_name("Bob")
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

    // Parse tasks
    let selected_tasks: Vec<&str> = args.tasks.split(',').map(|s| s.trim()).collect();
    let valid_tasks: HashSet<&str> = ["greet", "long", "large", "timeout"]
        .iter()
        .cloned()
        .collect();
    let invalid_tasks: Vec<&str> = selected_tasks
        .iter()
        .filter(|&&task| !valid_tasks.contains(task))
        .cloned()
        .collect();

    if !invalid_tasks.is_empty() {
        error!(
            "Invalid tasks: {:?}. Valid tasks are: {:?}",
            invalid_tasks, valid_tasks
        );
        std::process::exit(1);
    }

    if selected_tasks.is_empty() {
        error!("At least one task must be specified.");
        std::process::exit(1);
    }

    info!("Starting Bob LiveKit RPC Client");
    info!("URL: {}", args.url);
    info!("Room: {}", args.room_name);
    info!("Tasks: {:?}", selected_tasks);

    // Create token
    let token_bob = create_token(&args.api_key, &args.api_secret, &args.room_name);

    // Create room and service
    let (room_bob, mut _rx_bob) = Room::connect(&args.url, &token_bob, RoomOptions::default())
        .await
        .unwrap();
    let rpc_bob = Arc::new(Mutex::new(ExtRpcService::new()));

    // Setup room
    let mut rpc_bob_guard = rpc_bob.lock().await;
    rpc_bob_guard.setup_room(Arc::new(room_bob));

    info!("Bob connected to room");

    // Check available methods
    sleep(Duration::from_secs(1)).await; // Give time for Alice to register methods

    let remote_methods = rpc_bob_guard.get_remote_methods()?;
    info!("Methods available: {:?}", remote_methods);
    std::mem::drop(rpc_bob_guard);

    // Prepare tasks based on selection
    let mut tasks = Vec::new();
    let mut task_names = Vec::new();

    if selected_tasks.contains(&"greet") {
        let rpc_bob_clone = rpc_bob.clone();
        let greet_task: tokio::task::JoinHandle<Result<Vec<u8>, ExtRpcError>> =
            tokio::spawn(async move {
                let start_time = std::time::Instant::now();
                let rpc_guard = rpc_bob_clone.lock().await;
                let result = rpc_guard
                    .perform_rpc(
                        "alice".to_string(),
                        "greet".to_string(),
                        b"initial".to_vec(),
                        None,
                    )
                    .await;
                let duration = start_time.elapsed();
                info!("Greet RPC completed in {:?}ms", duration.as_millis());
                result
            });
        tasks.push(greet_task);
        task_names.push("Greet RPC".to_string());
    }

    if selected_tasks.contains(&"long") {
        let rpc_bob_clone = rpc_bob.clone();
        let long_task: tokio::task::JoinHandle<Result<Vec<u8>, ExtRpcError>> =
            tokio::spawn(async move {
                let start_time = std::time::Instant::now();
                let rpc_guard = rpc_bob_clone.lock().await;
                let result = rpc_guard
                    .perform_rpc("alice".to_string(), "long".to_string(), Vec::new(), None)
                    .await;
                let duration = start_time.elapsed();
                info!("Long RPC completed in {:?}ms", duration.as_millis());
                result
            });
        tasks.push(long_task);
        task_names.push("Long RPC".to_string());
    }

    if selected_tasks.contains(&"large") {
        // Large binary payload
        let img_path = Path::new("examples/img_req.png");
        let img = tokio::fs::read(img_path).await?;

        let rpc_bob_clone = rpc_bob.clone();
        let large_task: tokio::task::JoinHandle<Result<Vec<u8>, ExtRpcError>> =
            tokio::spawn(async move {
                let start_time = std::time::Instant::now();
                let rpc_guard = rpc_bob_clone.lock().await;
                let result = rpc_guard
                    .perform_rpc("alice".to_string(), "large".to_string(), img, None)
                    .await;
                let duration = start_time.elapsed();
                info!("Large RPC completed in {:?}ms", duration.as_millis());
                result
            });
        tasks.push(large_task);
        task_names.push("Large RPC".to_string());
    }

    if selected_tasks.contains(&"timeout") {
        let rpc_bob_clone = rpc_bob.clone();
        let timeout_task: tokio::task::JoinHandle<Result<Vec<u8>, ExtRpcError>> =
            tokio::spawn(async move {
                let rpc_guard = rpc_bob_clone.lock().await;
                rpc_guard
                    .perform_rpc(
                        "alice".to_string(),
                        "long".to_string(),
                        Vec::new(),
                        Some(1000),
                    )
                    .await
            });
        tasks.push(timeout_task);
        task_names.push("Timeout RPC".to_string());
    }

    // Gather results
    let results = futures::future::join_all(tasks).await;

    // Format results for better readability
    info!("{}", "=".repeat(50));
    info!("RPC RESULTS SUMMARY");
    info!("{}", "=".repeat(50));

    // Helper function to format result
    fn format_result(
        name: &str,
        result: &Result<Vec<u8>, ExtRpcError>,
        max_length: usize,
    ) -> String {
        match result {
            Ok(data) => {
                let result_str = if data.len() > max_length {
                    format!("<binary data: {} bytes>", data.len())
                } else {
                    String::from_utf8_lossy(data).to_string()
                };
                format!("✅ {}: {}", name, result_str)
            }
            Err(e) => format!("❌ {}: Exception - {}", name, e.to_string()),
        }
    }

    // Log results for each task
    for (name, result) in task_names.iter().zip(results.iter()) {
        let result: Result<Vec<u8>, ExtRpcError> = match result {
            Ok(Ok(data)) => Ok(data.clone()),
            Ok(Err(e)) => Err(e.clone()),
            Err(e) => Err(ExtRpcError::new(
                ErrorCode::UnknownError,
                e.to_string(),
                None,
            )),
        };
        info!("{}", format_result(name, &result, 100));
    }

    info!("{}", "=".repeat(50));

    Ok(())
}
