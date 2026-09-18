from typing import Optional
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource, SERVICE_NAME, DEPLOYMENT_ENVIRONMENT
from .config import UptraceConfig
from .sampling import create_sampler


def setup_trace_provider(config: UptraceConfig) -> Optional[TracerProvider]:
    """
    Set up OpenTelemetry trace provider with Uptrace OTLP exporter.

    This configures:
    - Service identification (name, environment)
    - Trace sampling based on configuration
    - OTLP exporter with authentication
    - Batch span processor for async export

    Args:
        config: UptraceConfig instance with tracing configuration

    Returns:
        TracerProvider instance if tracing is enabled, None otherwise
    """
    # Check if tracing is enabled and configured
    if not config.is_tracing_available():
        print("[TRACING] Uptrace tracing is disabled or not configured")
        return None

    try:
        # Get OTLP endpoint from DSN
        endpoint = config.get_otlp_endpoint()
        if not endpoint:
            print("[TRACING] Failed to parse OTLP endpoint from Uptrace DSN")
            return None

        # Get authentication headers
        headers = config.get_otlp_headers()

        # Create resource with service metadata
        resource = Resource.create(
            attributes={
                SERVICE_NAME: config.uptrace_service_name,
                DEPLOYMENT_ENVIRONMENT: config.uptrace_deployment_environment.value,
            }
        )

        # Create sampler
        sampler = create_sampler(config)

        # Create trace provider with resource and sampler
        provider = TracerProvider(
            resource=resource,
            sampler=sampler,
        )

        # Create OTLP exporter
        otlp_exporter = OTLPSpanExporter(
            endpoint=endpoint,
            headers=headers,
            timeout=config.uptrace_export_timeout_seconds,
        )

        # Create batch span processor
        span_processor = BatchSpanProcessor(
            span_exporter=otlp_exporter,
            max_export_batch_size=config.uptrace_export_max_batch_size,
            schedule_delay_millis=5000,  # Export every 5 seconds
        )

        # Add processor to provider
        provider.add_span_processor(span_processor)

        # Set as global trace provider
        trace.set_tracer_provider(provider)

        print(
            f"[TRACING] Uptrace tracing initialized successfully\n"
            f"  - Service: {config.uptrace_service_name}\n"
            f"  - Environment: {config.uptrace_deployment_environment.value}\n"
            f"  - Endpoint: {endpoint}\n"
            f"  - Sample Rate: {config.uptrace_trace_sample_rate * 100}%"
        )

        return provider

    except Exception as e:
        print(f"[TRACING] Failed to initialize Uptrace tracing: {e}")
        return None
