use std::time::{Duration, Instant};
use tracing::info;

/// Tracks FPS for each video topic
///
/// Monitors frame publishing/consuming rate and logs performance metrics
/// for video streams. Calculates and reports FPS every second.
#[derive(Debug)]
pub struct FpsTracker {
    frame_count: u64,
    last_time: Instant,
}

impl Default for FpsTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl FpsTracker {
    /// Create a new FPS tracker
    pub fn new() -> Self {
        Self {
            frame_count: 0,
            last_time: Instant::now(),
        }
    }

    /// Update frame count and log FPS every second
    ///
    /// # Arguments
    /// * `topic` - The topic name for logging
    /// * `prefix` - The prefix to use in the log message (e.g. "Publishing" or "Receiving")
    pub fn update(&mut self, topic: &str, prefix: &str) {
        self.frame_count += 1;
        let now = Instant::now();
        let duration = now.duration_since(self.last_time);

        if duration >= Duration::from_secs(1) {
            let fps = self.frame_count as f64 / duration.as_secs_f64();
            info!("{} FPS for {}: {:.2}", prefix, topic, fps);
            self.frame_count = 0;
            self.last_time = now;
        }
    }
}
