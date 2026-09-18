"""Custom exceptions for the Cloud Intelligence Client"""


class CloudIntelligenceError(Exception):
    """Base exception for cloud intelligence client errors"""


class ConnectionError(CloudIntelligenceError):
    """Raised when connection to LiveKit room fails"""


class SkillCallError(CloudIntelligenceError):
    """Raised when a skill call fails"""


class SkillNotFoundError(CloudIntelligenceError):
    """Raised when a requested skill is not found"""
