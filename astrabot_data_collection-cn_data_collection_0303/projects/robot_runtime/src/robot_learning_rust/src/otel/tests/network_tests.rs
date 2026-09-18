#[cfg(test)]
mod tests {
    use crate::otel::metrics::*;
    use crate::otel::setup::setup_logging;
    use opentelemetry::global;
    use std::sync::Once;
    use std::thread;
    use std::time::Duration as StdDuration;
    use std::time::{Duration, Instant};
    use sysinfo::Networks;

    static INIT: Once = Once::new();

    fn setup_test_logging() {
        INIT.call_once(|| {
            setup_logging("test-service");
        });
    }

    #[tokio::test]
    async fn test_network_metrics_creation() {
        setup_test_logging();
        let network_metrics = create_network_metrics(global::meter("test-service"));

        assert!(network_metrics.last_update() <= Instant::now());
    }

    #[tokio::test]
    async fn test_network_metrics_new() {
        setup_test_logging();
        let network_metrics = NetworkMetrics::new(global::meter("test-service-2"));

        assert!(network_metrics.last_update() <= Instant::now());
    }

    #[tokio::test]
    async fn test_update_metrics_throttling() {
        setup_test_logging();
        let mut network_metrics = NetworkMetrics::new(global::meter("test-service-3"));
        let _initial_update_time = network_metrics.last_update();

        network_metrics.update_metrics();
        let first_update_time = network_metrics.last_update();

        network_metrics.update_metrics();
        let second_update_time = network_metrics.last_update();

        assert_eq!(first_update_time, second_update_time);

        thread::sleep(StdDuration::from_secs(2));
        network_metrics.update_metrics();
        let third_update_time = network_metrics.last_update();

        assert!(third_update_time > second_update_time);
    }

    #[tokio::test]
    async fn test_multiple_network_metrics_instances() {
        setup_test_logging();
        let _network_metrics_1 = create_network_metrics(global::meter("test-service-4"));
        let _network_metrics_2 = create_network_metrics(global::meter("test-service-4"));
    }

    #[test]
    fn test_network_metrics_basic_functionality() {
        let mut networks = Networks::new_with_refreshed_list();
        networks.refresh();

        let total_sent: u64 = networks
            .iter()
            .map(|(_, data)| data.total_transmitted())
            .sum();

        let total_received: u64 = networks.iter().map(|(_, data)| data.total_received()).sum();

        assert!(total_sent < u64::MAX);
        assert!(total_received < u64::MAX);
    }

    #[tokio::test]
    async fn test_network_metrics_reporter_creation() {
        setup_test_logging();
        let reporter =
            NetworkMetricsReporter::new(global::meter("test-reporter"), Duration::from_millis(100));

        thread::sleep(StdDuration::from_millis(250));

        reporter.stop();
    }

    #[tokio::test]
    async fn test_network_metrics_reporter_factory() {
        setup_test_logging();
        let reporter = start_network_metrics_reporting(global::meter("test-reporter-2"), 1);

        thread::sleep(StdDuration::from_millis(100));

        drop(reporter);
    }

    #[tokio::test]
    async fn test_network_metrics_reporter_lifecycle() {
        setup_test_logging();
        let reporter = NetworkMetricsReporter::new(
            global::meter("test-reporter-3"),
            Duration::from_millis(50),
        );

        assert!(reporter.is_running());

        reporter.stop();
        assert!(!reporter.is_running());

        thread::sleep(StdDuration::from_millis(100));
    }

    #[tokio::test]
    async fn test_network_metrics_reporter_drop() {
        setup_test_logging();
        {
            let _reporter = NetworkMetricsReporter::new(
                global::meter("test-reporter-4"),
                Duration::from_millis(50),
            );
            thread::sleep(StdDuration::from_millis(100));
        }

        thread::sleep(StdDuration::from_millis(50));
    }
}
