use opentelemetry::global;
use opentelemetry_appender_tracing::layer::OpenTelemetryTracingBridge;
use opentelemetry_otlp::{LogExporter, MetricExporter, SpanExporter};
use opentelemetry_sdk::logs::SdkLoggerProvider;
use opentelemetry_sdk::metrics::SdkMeterProvider;
use opentelemetry_sdk::trace::SdkTracerProvider;
use opentelemetry_sdk::Resource;
use std::sync::OnceLock;
use tracing_subscriber::prelude::*;
use tracing_subscriber::{registry::Registry, EnvFilter, Layer as SubscriberLayer};

fn get_resource(service_name: &str) -> Resource {
    static RESOURCE: OnceLock<Resource> = OnceLock::new();
    RESOURCE
        .get_or_init(|| {
            Resource::builder()
                .with_service_name(service_name.to_string())
                .build()
        })
        .clone()
}

#[cfg(feature = "trace")]
pub fn init_traces(service_name: &str) {
    let exporter = SpanExporter::builder()
        .with_tonic()
        .build()
        .expect("Failed to create span exporter");
    let tracer = SdkTracerProvider::builder()
        .with_resource(get_resource(service_name))
        .with_batch_exporter(exporter)
        .build();

    global::set_tracer_provider(tracer);
}

#[cfg(feature = "metrics")]
pub fn init_metrics(service_name: &str) {
    let exporter = MetricExporter::builder()
        .with_tonic()
        .build()
        .expect("Failed to create metric exporter");

    let meter = SdkMeterProvider::builder()
        .with_periodic_exporter(exporter)
        .with_resource(get_resource(service_name))
        .build();

    global::set_meter_provider(meter);
}

pub fn init_logs(service_name: &str) -> SdkLoggerProvider {
    let exporter = LogExporter::builder()
        .with_tonic()
        .build()
        .expect("Failed to create log exporter");

    SdkLoggerProvider::builder()
        .with_resource(get_resource(service_name))
        .with_batch_exporter(exporter)
        .build()
}

pub fn get_layers(service_name: &str) -> Vec<Box<dyn SubscriberLayer<Registry> + Send + Sync>> {
    let logger_provider = init_logs(service_name);
    let otel_layer = OpenTelemetryTracingBridge::new(&logger_provider);
    let filter_otel = EnvFilter::new("info")
        .add_directive("hyper=off".parse().unwrap())
        .add_directive("tonic=off".parse().unwrap())
        .add_directive("h2=off".parse().unwrap())
        .add_directive("reqwest=off".parse().unwrap());
    let otel_layer = otel_layer.with_filter(filter_otel);

    let rust_log = std::env::var("RUST_LOG").unwrap_or("info".to_string());
    let filter_fmt = EnvFilter::new(rust_log).add_directive("opentelemetry=debug".parse().unwrap());
    let fmt_layer = tracing_subscriber::fmt::layer()
        .with_thread_names(true)
        .with_filter(filter_fmt);

    vec![otel_layer.boxed(), fmt_layer.boxed()]
}

pub fn get_subscriber(service_name: &str) -> impl tracing::Subscriber + Send + Sync {
    let layers = get_layers(service_name);
    tracing_subscriber::registry().with(layers)
}

pub fn setup_logging(service_name: &str) {
    get_subscriber(service_name).init();

    #[cfg(feature = "trace")]
    init_traces(service_name);

    #[cfg(feature = "metrics")]
    init_metrics(service_name);
}
