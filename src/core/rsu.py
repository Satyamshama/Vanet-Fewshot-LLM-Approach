"""
Roadside Unit (RSU) implementation for VANET
"""

import time
from typing import Dict, List, Optional
from dataclasses import dataclass, field

from .message import Message, MessageType, Position
from .vehicle import Vehicle
from ..utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RegisteredVehicle:
    """Information about registered vehicle"""
    vehicle_id: str
    position: Position
    registration_time: float
    last_update: float
    services_used: List[str] = field(default_factory=list)


class RSU:
    """Roadside Unit for V2I communication"""
    
    def __init__(
        self,
        rsu_id: str,
        position: Position,
        coverage_radius: float = 500.0
    ):
        self.rsu_id = rsu_id
        self.position = position
        self.coverage_radius = coverage_radius
        
        # Registered vehicles
        self.registered_vehicles: Dict[str, RegisteredVehicle] = {}
        
        # Traffic information database
        self.traffic_info: Dict[str, Dict] = {}
        
        # Services
        self.available_services = [
            "internet_access",
            "traffic_info",
            "navigation",
            "emergency_relay"
        ]
        
        # Statistics
        self.stats = {
            "vehicles_registered": 0,
            "messages_relayed": 0,
            "services_provided": 0
        }
        
        logger.info(f"RSU {rsu_id} initialized at position {position.latitude}, {position.longitude}")
    
    def is_vehicle_in_range(self, vehicle_position: Position) -> bool:
        """Check if vehicle is within RSU coverage"""
        distance = self.position.distance_to(vehicle_position)
        return distance <= self.coverage_radius
    
    def register_vehicle(self, vehicle_id: str, position: Position) -> bool:
        """Register a vehicle with the RSU"""
        if not self.is_vehicle_in_range(position):
            return False
        
        current_time = time.time()
        
        if vehicle_id in self.registered_vehicles:
            # Update existing registration
            vehicle = self.registered_vehicles[vehicle_id]
            vehicle.position = position
            vehicle.last_update = current_time
        else:
            # New registration
            self.registered_vehicles[vehicle_id] = RegisteredVehicle(
                vehicle_id=vehicle_id,
                position=position,
                registration_time=current_time,
                last_update=current_time
            )
            self.stats["vehicles_registered"] += 1
            logger.info(f"RSU {self.rsu_id} registered vehicle {vehicle_id}")
        
        return True
    
    def deregister_vehicle(self, vehicle_id: str):
        """Deregister a vehicle"""
        if vehicle_id in self.registered_vehicles:
            del self.registered_vehicles[vehicle_id]
            logger.info(f"RSU {self.rsu_id} deregistered vehicle {vehicle_id}")
    
    def update_vehicle_position(self, vehicle_id: str, position: Position):
        """Update vehicle position"""
        if vehicle_id in self.registered_vehicles:
            vehicle = self.registered_vehicles[vehicle_id]
            vehicle.position = position
            vehicle.last_update = time.time()
            
            # Check if still in range
            if not self.is_vehicle_in_range(position):
                self.deregister_vehicle(vehicle_id)
    
    def get_registered_vehicles(self) -> List[str]:
        """Get list of registered vehicle IDs"""
        return list(self.registered_vehicles.keys())
    
    def receive_message(self, message: Message, sender_id: str) -> Optional[Message]:
        """Receive and process message from vehicle"""
        # Register vehicle if not already registered
        if sender_id not in self.registered_vehicles:
            self.register_vehicle(sender_id, message.position)
        
        # Process message
        if message.message_type == MessageType.EMERGENCY:
            return self._process_emergency(message)
        elif message.message_type == MessageType.TRAFFIC:
            return self._process_traffic(message)
        elif message.destination_id != "broadcast" and message.destination_id in self.registered_vehicles:
            return self._relay_message(message)
        
        return None
    
    def _process_emergency(self, message: Message) -> Message:
        """Process emergency message"""
        logger.warning(
            f"RSU {self.rsu_id} received emergency message from {message.sender_id}"
        )
        
        # Broadcast to all registered vehicles
        # Create relayed emergency message
        relayed_message = Message(
            message_id=message.message_id,
            message_type=MessageType.EMERGENCY,
            sender_id=self.rsu_id,
            destination_id="broadcast",
            timestamp=time.time(),
            position=self.position,
            payload=message.payload,
            ttl=message.ttl,
            hop_count=0
        )
        
        self.stats["messages_relayed"] += 1
        return relayed_message
    
    def _process_traffic(self, message: Message):
        """Process traffic information message"""
        # Store traffic information
        location_key = f"{message.position.latitude}_{message.position.longitude}"
        self.traffic_info[location_key] = {
            "position": message.position,
            "info": message.payload,
            "timestamp": time.time()
        }
        logger.info(f"RSU {self.rsu_id} updated traffic information")
    
    def _relay_message(self, message: Message) -> Optional[Message]:
        """Relay message to destination vehicle"""
        if message.destination_id in self.registered_vehicles:
            self.stats["messages_relayed"] += 1
            return message
        return None
    
    def broadcast_traffic_info(self) -> List[Message]:
        """Broadcast traffic information to registered vehicles"""
        messages = []
        current_time = time.time()
        
        # Remove old traffic info (older than 5 minutes)
        expired_keys = [
            key for key, info in self.traffic_info.items()
            if current_time - info["timestamp"] > 300
        ]
        for key in expired_keys:
            del self.traffic_info[key]
        
        # Create traffic info messages
        for info in self.traffic_info.values():
            from .message import MessageFactory
            message = MessageFactory.create_traffic_message(
                self.rsu_id,
                info["position"],
                info["info"]
            )
            messages.append(message)
        
        return messages
    
    def provide_service(self, vehicle_id: str, service_type: str) -> bool:
        """Provide service to vehicle"""
        if vehicle_id not in self.registered_vehicles:
            return False
        
        if service_type not in self.available_services:
            return False
        
        vehicle = self.registered_vehicles[vehicle_id]
        vehicle.services_used.append(service_type)
        self.stats["services_provided"] += 1
        logger.info(f"RSU {self.rsu_id} provided {service_type} to vehicle {vehicle_id}")
        
        return True
    
    def get_traffic_info(self, position: Position, radius: float = 1000.0) -> List[Dict]:
        """Get traffic information near a position"""
        traffic_list = []
        for info in self.traffic_info.values():
            distance = position.distance_to(info["position"])
            if distance <= radius:
                traffic_list.append(info["info"])
        return traffic_list
    
    def get_statistics(self) -> Dict:
        """Get RSU statistics"""
        return {
            **self.stats,
            "currently_registered": len(self.registered_vehicles),
            "traffic_info_count": len(self.traffic_info)
        }
    
    def cleanup(self):
        """Cleanup expired registrations"""
        current_time = time.time()
        timeout = 10.0  # 10 seconds timeout
        
        expired_vehicles = [
            vid for vid, vehicle in self.registered_vehicles.items()
            if current_time - vehicle.last_update > timeout
        ]
        
        for vid in expired_vehicles:
            self.deregister_vehicle(vid)

