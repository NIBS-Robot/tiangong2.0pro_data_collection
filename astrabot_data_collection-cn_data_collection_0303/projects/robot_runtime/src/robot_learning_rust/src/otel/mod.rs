pub mod metrics;
pub mod setup;

#[cfg(test)]
mod tests;

// Re-export commonly used items for convenience
pub use metrics::{
    create_network_metrics, start_network_metrics_reporting, NetworkMetrics, NetworkMetricsReporter,
};
pub use setup::{get_layers, get_subscriber, init_logs, init_metrics, init_traces, setup_logging};
