use super::network::NetworkMetrics;
use opentelemetry::metrics::Meter;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

pub struct NetworkMetricsReporter {
    _handle: JoinHandle<()>,
    shutdown: Arc<AtomicBool>,
}

impl NetworkMetricsReporter {
    pub fn new(meter: Meter, interval: Duration) -> Self {
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_clone = Arc::clone(&shutdown);

        let handle = thread::spawn(move || {
            let mut network_metrics = NetworkMetrics::new(meter);

            while !shutdown_clone.load(Ordering::Relaxed) {
                network_metrics.update_metrics();
                thread::sleep(interval);
            }
        });

        Self {
            _handle: handle,
            shutdown,
        }
    }

    pub fn stop(&self) {
        self.shutdown.store(true, Ordering::Relaxed);
    }

    pub fn is_running(&self) -> bool {
        !self.shutdown.load(Ordering::Relaxed)
    }
}

impl Drop for NetworkMetricsReporter {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn start_network_metrics_reporting(
    meter: Meter,
    interval_seconds: u64,
) -> NetworkMetricsReporter {
    NetworkMetricsReporter::new(meter, Duration::from_secs(interval_seconds))
}
