use anyhow::{Context, Result};
use clap::Parser;
use dora_node_api::dora_core::config::NodeId;
use dora_node_api::DoraNode;
use robot_daemon::{config::RobotDaemonConfig, robotd::RobotDaemon};
use robot_learning_rust::otel;
use std::sync::Arc;
use tracing::info;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long = "dora-node-id")]
    dora_node_id: Option<String>,
}

/// Load configuration with a clear priority order:
/// 1. JSON file (if DORA_GRAPH_CONFIG_PATH and DORA_NODE_ID are set)
/// 2. Environment variables (fallback)
fn load_config() -> Result<RobotDaemonConfig> {
    // Try JSON file first (Dora integration)
    if let (Ok(config_dir), Ok(node_id)) = (
        std::env::var("DORA_GRAPH_CONFIG_PATH"),
        std::env::var("DORA_NODE_ID"),
    ) {
        let config_file = format!("{config_dir}/{node_id}.json");

        match RobotDaemonConfig::from_json_file(&config_file) {
            Ok(config) => {
                info!("✅ Loaded configuration from JSON: {}", config_file);
                return Ok(config);
            }
            Err(e) => {
                info!("⚠️  Could not load JSON config ({}): {}", config_file, e);
                info!("   Falling back to environment variables...");
            }
        }
    }

    // Fallback to environment variables
    info!("📄 Loading configuration from environment variables");
    #[allow(deprecated)]
    RobotDaemonConfig::from_env().context("Failed to load configuration from environment variables")
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<()> {
    // Parse command line arguments
    let args = Args::parse();

    // Load configuration
    let config = load_config()?;

    // Extract identity for logging (use a default if not available)
    let service_name = "robot-daemon";

    // Setup logging and tracing
    let subscriber = otel::get_subscriber(service_name);
    let _log_subscriber = tracing::subscriber::set_default(subscriber);

    #[cfg(feature = "trace")]
    otel::init_traces(service_name);

    #[cfg(feature = "metrics")]
    otel::init_metrics(service_name);

    info!("🚀 Starting Robot Daemon");
    info!("   LiveKit URL: {}", config.livekit_url);
    info!("   Auth Provider: {:?}", config.auth_config.provider);

    // Initialize Dora node - use command line node_id if provided, otherwise use env
    let (dora_node, dora_events) = if let Some(node_id) = args.dora_node_id {
        info!(
            "Initializing Dora node with ID from command line: {}",
            node_id
        );
        DoraNode::init_from_node_id(NodeId::from(node_id))
    } else {
        info!("Initializing Dora node from environment variables");
        DoraNode::init_from_env()
    }
    .map_err(|e| anyhow::anyhow!("Failed to initialize Dora node: {}", e))?;

    // Create and initialize the robot daemon with the Dora node
    let mut daemon =
        RobotDaemon::new(config, dora_node).context("Failed to create robot daemon")?;

    let room_events = daemon
        .initialize()
        .await
        .context("Failed to initialize robot daemon")?;

    info!("✅ Robot Daemon initialized successfully");

    // Convert to Arc and run the unified event loop
    let daemon_arc = Arc::new(daemon);
    daemon_arc
        .run_event_loop(room_events, dora_events)
        .await
        .context("Error in robot daemon event loop")?;

    Ok(())
}
