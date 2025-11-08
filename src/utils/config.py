"""
Configuration management for VANET
"""

import json
import os
from typing import Dict, Any
from pathlib import Path


class Config:
    """Configuration manager"""
    
    def __init__(self, config_file: str = "config/default_config.json"):
        self.config_file = config_file
        self.config: Dict[str, Any] = {}
        self.load_config()
    
    def load_config(self):
        """Load configuration from file"""
        config_path = Path(self.config_file)
        
        if config_path.exists():
            with open(config_path, 'r') as f:
                self.config = json.load(f)
        else:
            # Use default configuration
            self.config = self._get_default_config()
            self.save_config()
    
    def save_config(self):
        """Save configuration to file"""
        config_path = Path(self.config_file)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=4)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value"""
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any):
        """Set configuration value"""
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            "network": {
                "communication_range": 300,
                "beacon_interval": 1.0,
                "message_ttl": 10.0
            },
            "vehicle": {
                "default_speed": 60,
                "position_update_interval": 0.1
            },
            "logging": {
                "level": "INFO"
            }
        }

