"""
Routing protocols for VANET
"""

import time
from typing import Dict, List, Optional
from ..core.message import Message, MessageType
from ..core.vehicle import Vehicle
from ..utils.logger import get_logger

logger = get_logger(__name__)


class AODVRouting:
    """AODV (Ad-hoc On-demand Distance Vector) routing protocol"""
    
    def __init__(self):
        self.route_table: Dict[str, Dict] = {}
        self.pending_requests: Dict[str, float] = {}
        self.route_timeout = 30.0
        self.sequence_number = 0
    
    def discover_route(self, vehicle: Vehicle, destination_id: str) -> bool:
        """Discover route to destination"""
        # Check if route exists
        if destination_id in self.route_table:
            route = self.route_table[destination_id]
            if time.time() - route["timestamp"] < self.route_timeout:
                return True
        
        # Send route request
        request_id = f"{vehicle.vehicle_id}_{destination_id}_{int(time.time())}"
        self.pending_requests[request_id] = time.time()
        
        from ..core.message import MessageFactory
        route_request = MessageFactory.create_route_request(
            vehicle.vehicle_id,
            destination_id,
            request_id
        )
        
        vehicle.send_message(route_request, "broadcast")
        return False
    
    def get_next_hop(self, vehicle: Vehicle, destination_id: str) -> Optional[str]:
        """Get next hop for destination"""
        if destination_id in self.route_table:
            route = self.route_table[destination_id]
            if time.time() - route["timestamp"] < self.route_timeout:
                return route["next_hop"]
        return None
    
    def update_route(
        self,
        destination: str,
        next_hop: str,
        hop_count: int
    ):
        """Update route table"""
        self.route_table[destination] = {
            "next_hop": next_hop,
            "hop_count": hop_count,
            "timestamp": time.time()
        }


class GPSRRouting:
    """GPSR (Greedy Perimeter Stateless Routing) protocol"""
    
    def __init__(self):
        pass
    
    def get_next_hop(
        self,
        vehicle: Vehicle,
        destination_position
    ) -> Optional[str]:
        """Get next hop using greedy forwarding"""
        neighbors = vehicle.get_neighbors_in_range()
        
        if not neighbors:
            return None
        
        # Find neighbor closest to destination
        min_distance = float('inf')
        next_hop = None
        
        for neighbor_id in neighbors:
            neighbor = vehicle.neighbors.get(neighbor_id)
            if neighbor:
                distance = neighbor.position.distance_to(destination_position)
                if distance < min_distance:
                    min_distance = distance
                    next_hop = neighbor_id
        
        return next_hop
    
    def is_closer_to_destination(
        self,
        vehicle: Vehicle,
        neighbor_position,
        destination_position
    ) -> bool:
        """Check if neighbor is closer to destination"""
        vehicle_distance = vehicle.position.distance_to(destination_position)
        neighbor_distance = neighbor_position.distance_to(destination_position)
        return neighbor_distance < vehicle_distance

