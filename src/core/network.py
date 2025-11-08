"""
Network layer management for VANET
"""

import asyncio
import time
from typing import Dict, List, Optional, Callable
from collections import defaultdict

from .vehicle import Vehicle
from .rsu import RSU
from .message import Message, Position
from ..utils.logger import get_logger

logger = get_logger(__name__)


class Network:
    """Network management for VANET"""
    
    def __init__(self):
        self.vehicles: Dict[str, Vehicle] = {}
        self.rsus: Dict[str, RSU] = {}
        self.message_delivery_stats: Dict[str, List[float]] = defaultdict(list)
        self.is_running = False
    
    def add_vehicle(self, vehicle: Vehicle):
        """Add vehicle to network"""
        self.vehicles[vehicle.vehicle_id] = vehicle
        logger.info(f"Added vehicle {vehicle.vehicle_id} to network")
    
    def remove_vehicle(self, vehicle_id: str):
        """Remove vehicle from network"""
        if vehicle_id in self.vehicles:
            del self.vehicles[vehicle_id]
            logger.info(f"Removed vehicle {vehicle_id} from network")
    
    def add_rsu(self, rsu: RSU):
        """Add RSU to network"""
        self.rsus[rsu.rsu_id] = rsu
        logger.info(f"Added RSU {rsu.rsu_id} to network")
    
    def remove_rsu(self, rsu_id: str):
        """Remove RSU from network"""
        if rsu_id in self.rsus:
            del self.rsus[rsu_id]
            logger.info(f"Removed RSU {rsu_id} from network")
    
    def get_vehicle(self, vehicle_id: str) -> Optional[Vehicle]:
        """Get vehicle by ID"""
        return self.vehicles.get(vehicle_id)
    
    def get_rsu(self, rsu_id: str) -> Optional[RSU]:
        """Get RSU by ID"""
        return self.rsus.get(rsu_id)
    
    def update_network_topology(self):
        """Update network topology based on positions"""
        vehicle_list = list(self.vehicles.values())
        
        # Update neighbor relationships
        for i, vehicle1 in enumerate(vehicle_list):
            for vehicle2 in vehicle_list[i+1:]:
                distance = vehicle1.position.distance_to(vehicle2.position)
                
                if distance <= vehicle1.communication_range:
                    # Vehicle2 is in range of vehicle1
                    vehicle1.add_neighbor(
                        vehicle2.vehicle_id,
                        vehicle2.position,
                        vehicle2.speed,
                        vehicle2.direction
                    )
                
                if distance <= vehicle2.communication_range:
                    # Vehicle1 is in range of vehicle2
                    vehicle2.add_neighbor(
                        vehicle1.vehicle_id,
                        vehicle1.position,
                        vehicle1.speed,
                        vehicle1.direction
                    )
        
        # Update RSU-vehicle relationships
        for rsu in self.rsus.values():
            for vehicle in self.vehicles.values():
                if rsu.is_vehicle_in_range(vehicle.position):
                    rsu.register_vehicle(vehicle.vehicle_id, vehicle.position)
                else:
                    rsu.deregister_vehicle(vehicle.vehicle_id)
    
    def deliver_message(self, message: Message, sender_id: str) -> bool:
        """Deliver message through network"""
        start_time = time.time()
        
        if message.is_broadcast():
            # Broadcast message
            delivered = False
            for vehicle in self.vehicles.values():
                if vehicle.vehicle_id != sender_id:
                    distance = vehicle.position.distance_to(message.position)
                    if distance <= vehicle.communication_range:
                        if vehicle.receive_message(message):
                            delivered = True
            
            # Also deliver to RSUs
            for rsu in self.rsus.values():
                if rsu.is_vehicle_in_range(message.position):
                    rsu.receive_message(message, sender_id)
            
            if delivered:
                delivery_time = time.time() - start_time
                self.message_delivery_stats[message.message_id].append(delivery_time)
                return True
        else:
            # Unicast message
            destination = message.destination_id
            
            # Check if destination is a vehicle
            if destination in self.vehicles:
                vehicle = self.vehicles[destination]
                if vehicle.receive_message(message):
                    delivery_time = time.time() - start_time
                    self.message_delivery_stats[message.message_id].append(delivery_time)
                    return True
            
            # Check if destination is an RSU
            if destination in self.rsus:
                rsu = self.rsus[destination]
                rsu.receive_message(message, sender_id)
                delivery_time = time.time() - start_time
                self.message_delivery_stats[message.message_id].append(delivery_time)
                return True
        
        return False
    
    def get_network_statistics(self) -> Dict:
        """Get network-wide statistics"""
        total_messages_sent = sum(v.stats["messages_sent"] for v in self.vehicles.values())
        total_messages_received = sum(v.stats["messages_received"] for v in self.vehicles.values())
        total_messages_forwarded = sum(v.stats["messages_forwarded"] for v in self.vehicles.values())
        
        avg_delivery_time = 0.0
        if self.message_delivery_stats:
            all_times = [t for times in self.message_delivery_stats.values() for t in times]
            if all_times:
                avg_delivery_time = sum(all_times) / len(all_times)
        
        return {
            "vehicle_count": len(self.vehicles),
            "rsu_count": len(self.rsus),
            "total_messages_sent": total_messages_sent,
            "total_messages_received": total_messages_received,
            "total_messages_forwarded": total_messages_forwarded,
            "average_delivery_time": avg_delivery_time,
            "message_delivery_ratio": (
                total_messages_received / total_messages_sent
                if total_messages_sent > 0 else 0.0
            )
        }
    
    def cleanup(self):
        """Cleanup network state"""
        for vehicle in self.vehicles.values():
            vehicle.cleanup()
        
        for rsu in self.rsus.values():
            rsu.cleanup()

