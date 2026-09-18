"""
Unit tests for trace sampling logic.

This test verifies that the sampling configuration is correctly applied
and that different sample rates produce the expected samplers.
"""

import pytest
from opentelemetry.sdk.trace.sampling import TraceIdRatioBased
from datasethub_backend.tracing.config import UptraceConfig
from datasethub_backend.tracing.sampling import create_sampler


def test_default_sample_rate():
    """Test that default sample rate is 100% (1.0)"""
    config = UptraceConfig()
    assert config.uptrace_trace_sample_rate == 1.0


def test_create_sampler_with_100_percent():
    """Test sampler creation with 100% sample rate"""
    config = UptraceConfig(uptrace_trace_sample_rate=1.0)
    sampler = create_sampler(config)

    assert isinstance(sampler, TraceIdRatioBased)
    # TraceIdRatioBased with rate=1.0 should sample all traces


def test_create_sampler_with_50_percent():
    """Test sampler creation with 50% sample rate"""
    config = UptraceConfig(uptrace_trace_sample_rate=0.5)
    sampler = create_sampler(config)

    assert isinstance(sampler, TraceIdRatioBased)


def test_create_sampler_with_0_percent():
    """Test sampler creation with 0% sample rate"""
    config = UptraceConfig(uptrace_trace_sample_rate=0.0)
    sampler = create_sampler(config)

    assert isinstance(sampler, TraceIdRatioBased)
    # TraceIdRatioBased with rate=0.0 should sample no traces


def test_create_sampler_with_custom_rate():
    """Test sampler creation with custom sample rate"""
    config = UptraceConfig(uptrace_trace_sample_rate=0.25)
    sampler = create_sampler(config)

    assert isinstance(sampler, TraceIdRatioBased)


def test_sample_rate_validation_too_high():
    """Test that sample rate > 1.0 raises validation error"""
    with pytest.raises(ValueError, match="must be between 0.0 and 1.0"):
        UptraceConfig(uptrace_trace_sample_rate=1.5)


def test_sample_rate_validation_too_low():
    """Test that sample rate < 0.0 raises validation error"""
    with pytest.raises(ValueError, match="must be between 0.0 and 1.0"):
        UptraceConfig(uptrace_trace_sample_rate=-0.1)


def test_sample_rate_boundary_values():
    """Test that boundary values (0.0 and 1.0) are valid"""
    config_min = UptraceConfig(uptrace_trace_sample_rate=0.0)
    assert config_min.uptrace_trace_sample_rate == 0.0

    config_max = UptraceConfig(uptrace_trace_sample_rate=1.0)
    assert config_max.uptrace_trace_sample_rate == 1.0


def test_sampler_consistency():
    """Test that the same configuration produces consistent samplers"""
    config = UptraceConfig(uptrace_trace_sample_rate=0.75)

    sampler1 = create_sampler(config)
    sampler2 = create_sampler(config)

    assert type(sampler1) is type(sampler2)
    assert isinstance(sampler1, TraceIdRatioBased)
    assert isinstance(sampler2, TraceIdRatioBased)
