"""
V2I (Vehicle-to-Infrastructure) Communication Protocol
"""

from typing import Optional
from ..core.message import Message
from ..core.vehicle import Vehicle
from ..core.rsu import RSU
from ..utils.logger import get_logger

logger = get_logger(__name__)


class V2IProtocol:
    """V2I communication protocol implementation"""
    
    def __init__(self):
        self.service_registry: dict = {}
    
    def register_vehicle(self, vehicle: Vehicle, rsu: RSU) -> bool:
        """Register vehicle with RSU"""
        if rsu.is_vehicle_in_range(vehicle.position):
            return rsu.register_vehicle(vehicle.vehicle_id, vehicle.position)
        return False
    
    def send_message_to_rsu(
        self,
        vehicle: Vehicle,
        message: Message,
        rsu: RSU
    ) -> Optional[Message]:
        """Send message from vehicle to RSU"""
        if not rsu.is_vehicle_in_range(vehicle.position):
            logger.warning(f"Vehicle {vehicle.vehicle_id} out of RSU {rsu.rsu_id} range")
            return None
        
        # Register vehicle if not registered
        if vehicle.vehicle_id not in rsu.registered_vehicles:
            self.register_vehicle(vehicle, rsu)
        
        # Send message
        return rsu.receive_message(message, vehicle.vehicle_id)
    
    def request_service(
        self,
        vehicle: Vehicle,
        rsu: RSU,
        service_type: str
    ) -> bool:
        """Request service from RSU"""
        if not rsu.is_vehicle_in_range(vehicle.position):
            return False
        
        return rsu.provide_service(vehicle.vehicle_id, service_type)
    
    def get_traffic_info(
        self,
        vehicle: Vehicle,
        rsu: RSU,
        radius: float = 1000.0
    ) -> list:
        """Get traffic information from RSU"""
        if not rsu.is_vehicle_in_range(vehicle.position):
            return []
        
        return rsu.get_traffic_info(vehicle.position, radius)

