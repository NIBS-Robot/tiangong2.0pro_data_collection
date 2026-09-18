"""Unit tests for ExtRpcError"""

import pytest
from livekit_ext_rpc.error import ExtRpcError

pytestmark = pytest.mark.unit


class TestExtRpcError:
    """Test ExtRpcError functionality"""

    def test_error_creation(self):
        """Test creating error with code and message"""
        error = ExtRpcError(2001, "Test error")

        assert error.code == 2001
        assert error.message == "Test error"
        assert error.data is None

    def test_built_in_error_creation(self):
        """Test creating built-in errors"""
        error = ExtRpcError._built_in(ExtRpcError.ErrorCode.METHOD_NOT_FOUND)

        assert error.code == ExtRpcError.ErrorCode.METHOD_NOT_FOUND
        assert error.message == "Method not found at destination"

    def test_error_with_data(self):
        """Test error with additional data"""
        error = ExtRpcError._built_in(
            ExtRpcError.ErrorCode.METHOD_EXCEPTION, "stack trace"
        )

        assert error.code == ExtRpcError.ErrorCode.METHOD_EXCEPTION
        assert error.data == "stack trace"
