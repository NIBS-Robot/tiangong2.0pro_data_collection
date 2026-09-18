use opentelemetry::metrics::{Gauge, Meter};
use std::time::{Duration, Instant};
use sysinfo::Networks;

pub struct NetworkMetrics {
    _meter: Meter,
    bytes_sent_gauge: Gauge<u64>,
    bytes_received_gauge: Gauge<u64>,
    networks: Networks,
    last_update: Instant,
}

impl NetworkMetrics {
    pub fn new(meter: Meter) -> Self {
        let bytes_sent_gauge = meter
            .u64_gauge("network_bytes_sent")
            .with_description("Total bytes sent over network interfaces")
            .build();

        let bytes_received_gauge = meter
            .u64_gauge("network_bytes_received")
            .with_description("Total bytes received over network interfaces")
            .build();

        Self {
            _meter: meter,
            bytes_sent_gauge,
            bytes_received_gauge,
            networks: Networks::new_with_refreshed_list(),
            last_update: Instant::now(),
        }
    }

    pub fn update_metrics(&mut self) {
        let now = Instant::now();
        if now.duration_since(self.last_update) < Duration::from_secs(1) {
            return;
        }

        self.networks.refresh();

        let total_sent: u64 = self
            .networks
            .values()
            .map(|data| data.total_transmitted())
            .sum();

        let total_received: u64 = self
            .networks
            .values()
            .map(|data| data.total_received())
            .sum();

        self.bytes_sent_gauge.record(total_sent, &[]);
        self.bytes_received_gauge.record(total_received, &[]);

        self.last_update = now;
    }

    pub fn last_update(&self) -> Instant {
        self.last_update
    }
}

pub fn create_network_metrics(meter: Meter) -> NetworkMetrics {
    NetworkMetrics::new(meter)
}
