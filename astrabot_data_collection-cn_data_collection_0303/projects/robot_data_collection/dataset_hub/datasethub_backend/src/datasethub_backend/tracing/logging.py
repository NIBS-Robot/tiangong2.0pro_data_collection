from typing import Optional
from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter
from opentelemetry.sdk.resources import Resource, SERVICE_NAME, DEPLOYMENT_ENVIRONMENT
from loguru import logger
from .config import UptraceConfig, LogLevel


# Map Loguru levels to numeric values for comparison
LOG_LEVEL_VALUES = {
    LogLevel.DEBUG: 10,
    LogLevel.INFO: 20,
    LogLevel.WARNING: 30,
    LogLevel.ERROR: 40,
    LogLevel.CRITICAL: 50,
}

# Map Loguru level names to numeric values
LOGURU_LEVEL_MAP = {
    "TRACE": 5,
    "DEBUG": 10,
    "INFO": 20,
    "SUCCESS": 25,
    "WARNING": 30,
    "ERROR": 40,
    "CRITICAL": 50,
}


def setup_logging_export(config: UptraceConfig) -> Optional[LoggerProvider]:
    """
    Set up OpenTelemetry log export to Uptrace via Loguru sink.

    This configures:
    - Log severity filtering (only WARNING+ by default)
    - OTLP log exporter with authentication
    - Batch log record processor for async export
    - Loguru sink integration

    Args:
        config: UptraceConfig instance with logging configuration

    Returns:
        LoggerProvider instance if logging is enabled, None otherwise
    """
    # Check if tracing is enabled and configured
    if not config.is_tracing_available():
        print("[LOGGING] Uptrace logging is disabled or not configured")
        return None

    try:
        # Get OTLP endpoint from DSN
        endpoint = config.get_otlp_endpoint()
        if not endpoint:
            print("[LOGGING] Failed to parse OTLP endpoint from Uptrace DSN")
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

        # Create logger provider
        logger_provider = LoggerProvider(resource=resource)

        # Create OTLP log exporter
        otlp_log_exporter = OTLPLogExporter(
            endpoint=endpoint,
            headers=headers,
            timeout=config.uptrace_export_timeout_seconds,
        )

        # Create batch log record processor
        log_processor = BatchLogRecordProcessor(
            exporter=otlp_log_exporter,
            max_export_batch_size=config.uptrace_export_max_batch_size,
            schedule_delay_millis=5000,  # Export every 5 seconds
        )

        # Add processor to logger provider
        logger_provider.add_log_record_processor(log_processor)

        # Create OpenTelemetry logging handler
        otel_handler = LoggingHandler(
            level=LOG_LEVEL_VALUES[config.uptrace_log_level_filter],
            logger_provider=logger_provider,
        )

        # Add OpenTelemetry sink to Loguru
        # This will capture all logs at the configured level and above
        logger.add(
            otel_handler,
            level=config.uptrace_log_level_filter.value,
            format="{message}",  # OpenTelemetry handler formats its own logs
            filter=lambda record: should_export_log(record, config),
        )

        print(
            f"[LOGGING] Uptrace logging initialized successfully\n"
            f"  - Service: {config.uptrace_service_name}\n"
            f"  - Environment: {config.uptrace_deployment_environment.value}\n"
            f"  - Endpoint: {endpoint}\n"
            f"  - Log Level Filter: {config.uptrace_log_level_filter.value}+"
        )

        return logger_provider

    except Exception as e:
        print(f"[LOGGING] Failed to initialize Uptrace logging: {e}")
        return None


def should_export_log(record: dict, config: UptraceConfig) -> bool:
    """
    Filter function to determine if a log record should be exported.

    Args:
        record: Loguru log record dictionary
        config: UptraceConfig instance with log level configuration

    Returns:
        True if log should be exported, False otherwise
    """
    # Get numeric value of the configured minimum level
    min_level = LOG_LEVEL_VALUES[config.uptrace_log_level_filter]

    # Get numeric value of the record's level
    record_level = LOGURU_LEVEL_MAP.get(record["level"].name, 0)

    # Export if record level is >= configured minimum
    return record_level >= min_level
