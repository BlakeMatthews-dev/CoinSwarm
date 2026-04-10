# Config Module - Feature Flags and Configuration
from .config_service import ConfigService, config, get_config_service
from .feature_flags import FLAGS, ServiceVersion

__all__ = ["FLAGS", "ConfigService", "ServiceVersion", "config", "get_config_service"]
