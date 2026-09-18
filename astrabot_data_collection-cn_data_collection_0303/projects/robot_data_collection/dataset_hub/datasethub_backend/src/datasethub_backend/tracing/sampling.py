from opentelemetry.sdk.trace.sampling import TraceIdRatioBased, Sampler
from .config import UptraceConfig


def create_sampler(config: UptraceConfig) -> Sampler:
    """
    Create a trace sampler based on configuration.

    Args:
        config: UptraceConfig instance with sampling configuration

    Returns:
        TraceIdRatioBased sampler with configured sample rate

    The TraceIdRatioBased sampler uses the trace ID to deterministically
    decide whether to sample a trace, ensuring consistent sampling across
    distributed services using the same trace ID.
    """
    return TraceIdRatioBased(rate=config.uptrace_trace_sample_rate)
