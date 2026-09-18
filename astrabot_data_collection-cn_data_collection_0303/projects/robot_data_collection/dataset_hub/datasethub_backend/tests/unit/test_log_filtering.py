"""
Unit tests for log level filtering.

This test verifies that only logs at WARNING level and above are exported
to Uptrace by default.
"""

from datasethub_backend.tracing.config import UptraceConfig, LogLevel
from datasethub_backend.tracing.logging import should_export_log, LOGURU_LEVEL_MAP


class MockLogRecord:
    """Mock Loguru log record for testing"""

    def __init__(self, level_name: str):
        self.level = type("Level", (), {"name": level_name})()


def test_default_log_level_filter():
    """Test that default log level filter is WARNING"""
    config = UptraceConfig()
    assert config.uptrace_log_level_filter == LogLevel.WARNING


def test_should_export_warning_log():
    """Test that WARNING logs should be exported"""
    config = UptraceConfig(uptrace_log_level_filter=LogLevel.WARNING)
    record = MockLogRecord("WARNING")

    assert should_export_log(record, config) is True


def test_should_export_error_log():
    """Test that ERROR logs should be exported"""
    config = UptraceConfig(uptrace_log_level_filter=LogLevel.WARNING)
    record = MockLogRecord("ERROR")

    assert should_export_log(record, config) is True


def test_should_export_critical_log():
    """Test that CRITICAL logs should be exported"""
    config = UptraceConfig(uptrace_log_level_filter=LogLevel.WARNING)
    record = MockLogRecord("CRITICAL")

    assert should_export_log(record, config) is True


def test_should_not_export_info_log():
    """Test that INFO logs should not be exported by default"""
    config = UptraceConfig(uptrace_log_level_filter=LogLevel.WARNING)
    record = MockLogRecord("INFO")

    assert should_export_log(record, config) is False


def test_should_not_export_debug_log():
    """Test that DEBUG logs should not be exported by default"""
    config = UptraceConfig(uptrace_log_level_filter=LogLevel.WARNING)
    record = MockLogRecord("DEBUG")

    assert should_export_log(record, config) is False


def test_should_not_export_trace_log():
    """Test that TRACE logs should not be exported by default"""
    config = UptraceConfig(uptrace_log_level_filter=LogLevel.WARNING)
    record = MockLogRecord("TRACE")

    assert should_export_log(record, config) is False


def test_custom_log_level_filter_error():
    """Test with custom log level filter set to ERROR"""
    config = UptraceConfig(uptrace_log_level_filter=LogLevel.ERROR)

    # Should export ERROR and CRITICAL
    assert should_export_log(MockLogRecord("ERROR"), config) is True
    assert should_export_log(MockLogRecord("CRITICAL"), config) is True

    # Should not export WARNING, INFO, DEBUG
    assert should_export_log(MockLogRecord("WARNING"), config) is False
    assert should_export_log(MockLogRecord("INFO"), config) is False
    assert should_export_log(MockLogRecord("DEBUG"), config) is False


def test_custom_log_level_filter_info():
    """Test with custom log level filter set to INFO"""
    config = UptraceConfig(uptrace_log_level_filter=LogLevel.INFO)

    # Should export INFO and above
    assert should_export_log(MockLogRecord("INFO"), config) is True
    assert should_export_log(MockLogRecord("WARNING"), config) is True
    assert should_export_log(MockLogRecord("ERROR"), config) is True
    assert should_export_log(MockLogRecord("CRITICAL"), config) is True

    # Should not export DEBUG
    assert should_export_log(MockLogRecord("DEBUG"), config) is False


def test_custom_log_level_filter_debug():
    """Test with custom log level filter set to DEBUG"""
    config = UptraceConfig(uptrace_log_level_filter=LogLevel.DEBUG)

    # Should export DEBUG and above
    assert should_export_log(MockLogRecord("DEBUG"), config) is True
    assert should_export_log(MockLogRecord("INFO"), config) is True
    assert should_export_log(MockLogRecord("WARNING"), config) is True
    assert should_export_log(MockLogRecord("ERROR"), config) is True
    assert should_export_log(MockLogRecord("CRITICAL"), config) is True


def test_loguru_level_map_completeness():
    """Test that all expected Loguru levels are mapped"""
    expected_levels = [
        "TRACE",
        "DEBUG",
        "INFO",
        "SUCCESS",
        "WARNING",
        "ERROR",
        "CRITICAL",
    ]

    for level in expected_levels:
        assert level in LOGURU_LEVEL_MAP
        assert isinstance(LOGURU_LEVEL_MAP[level], int)


def test_loguru_level_map_ordering():
    """Test that Loguru levels are correctly ordered"""
    assert LOGURU_LEVEL_MAP["TRACE"] < LOGURU_LEVEL_MAP["DEBUG"]
    assert LOGURU_LEVEL_MAP["DEBUG"] < LOGURU_LEVEL_MAP["INFO"]
    assert LOGURU_LEVEL_MAP["INFO"] < LOGURU_LEVEL_MAP["WARNING"]
    assert LOGURU_LEVEL_MAP["WARNING"] < LOGURU_LEVEL_MAP["ERROR"]
    assert LOGURU_LEVEL_MAP["ERROR"] < LOGURU_LEVEL_MAP["CRITICAL"]


def test_success_log_level_handling():
    """Test that SUCCESS logs are handled correctly (between INFO and WARNING)"""
    config = UptraceConfig(uptrace_log_level_filter=LogLevel.WARNING)

    # SUCCESS should not be exported with WARNING filter
    record = MockLogRecord("SUCCESS")
    assert should_export_log(record, config) is False


def test_log_filter_boundary():
    """Test log filtering at exact boundary"""
    config = UptraceConfig(uptrace_log_level_filter=LogLevel.WARNING)

    # Exactly at boundary should be exported
    assert should_export_log(MockLogRecord("WARNING"), config) is True

    # Just below boundary should not be exported
    assert should_export_log(MockLogRecord("INFO"), config) is False
