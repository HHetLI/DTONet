"""Hardware abstraction layer for scanner integration.

This module provides abstract interfaces for scanner hardware integration,
enabling the "scan-while-infer" pipeline described in the DTONet paper.
"""

from abc import ABC
from typing import Dict, Any

class ScannerInterface(ABC):
    """Abstract base class for scanner hardware integration."""
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        # Due to device protocol, here just set a placeholder
        self.device = None
        pass
