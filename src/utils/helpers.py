"""
Helper functions for VANET
"""

import random
import math
from typing import Tuple
from .config import Config


def generate_random_position(
    center_lat: float = 0.0,
    center_lon: float = 0.0,
    radius: float = 1000.0
) -> Tuple[float, float]:
    """Generate random position within radius"""
    # Generate random angle and distance
    angle = random.uniform(0, 2 * math.pi)
    distance = random.uniform(0, radius)
    
    # Convert to lat/lon (approximate)
    lat_offset = distance * math.cos(angle) / 111000  # ~111km per degree
    lon_offset = distance * math.sin(angle) / (111000 * math.cos(math.radians(center_lat)))
    
    return (center_lat + lat_offset, center_lon + lon_offset)


def calculate_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance between two points (Haversine formula)"""
    R = 6371000  # Earth radius in meters
    
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    
    a = (math.sin(dlat/2)**2 +
         math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon/2)**2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    
    return R * c


def format_bytes(size: int) -> str:
    """Format bytes to human readable format"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"


def validate_vehicle_id(vehicle_id: str) -> bool:
    """Validate vehicle ID format"""
    # Simple validation - can be enhanced
    return len(vehicle_id) > 0 and len(vehicle_id) <= 50

