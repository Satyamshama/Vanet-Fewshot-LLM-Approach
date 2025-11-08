"""
Vehicle node implementation for VANET
"""

import time
import asyncio
from typing import Dict, List, Optional, Set
from dataclasses import dataclass, field
from collections import deque

from .message import Message, MessageType, Position, MessagePriority
from ..utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Neighbor:
    """Neighbor vehicle information"""
    vehicle_id: str
    position: Position
    last_seen: float
    speed: float = 0.0
    direction: float = 0.0


@dataclass
class RouteEntry:
    """Route table entry"""
    destination: str
    next_hop: str
    hop_count: int
    sequence_number: int
    timestamp: float
    is_valid: bool = True


class Vehicle:
    """Vehicle node in VANET"""
    
    def __init__(
        self,
        vehicle_id: str,
        initial_position: Position,
        communication_range: float = 300.0,
        speed: float = 0.0,
        direction: float = 0.0
    ):
        self.vehicle_id = vehicle_id
        self.position = initial_position
        self.communication_range = communication_range
        self.speed = speed
        self.direction = direction
        
        # Neighbor management
        self.neighbors: Dict[str, Neighbor] = {}
        self.neighbor_timeout = 3.0
        
        # Message handling
        self.message_queue: deque = deque()
        self.received_messages: Set[str] = set()
        self.message_history: List[Message] = []
        
        # Routing
        self.route_table: Dict[str, RouteEntry] = {}
        self.pending_requests: Dict[str, float] = {}
        
        # Statistics
        self.stats = {
            "messages_sent": 0,
            "messages_received": 0,
            "messages_forwarded": 0,
            "routes_discovered": 0
        }
        
        self.is_active = True
        logger.info(f"Vehicle {vehicle_id} initialized at position {initial_position.latitude}, {initial_position.longitude}")
    
    def update_position(self, new_position: Position):
        """Update vehicle position"""
        self.position = new_position
    
    def update_movement(self, speed: float, direction: float):
        """Update vehicle speed and direction"""
        self.speed = speed
        self.direction = direction
    
    def add_neighbor(self, neighbor_id: str, position: Position, speed: float = 0.0, direction: float = 0.0):
        """Add or update neighbor information"""
        current_time = time.time()
        
        if neighbor_id in self.neighbors:
            # Update existing neighbor
            neighbor = self.neighbors[neighbor_id]
            neighbor.position = position
            neighbor.last_seen = current_time
            neighbor.speed = speed
            neighbor.direction = direction
        else:
            # Add new neighbor
            self.neighbors[neighbor_id] = Neighbor(
                vehicle_id=neighbor_id,
                position=position,
                last_seen=current_time,
                speed=speed,
                direction=direction
            )
            logger.debug(f"Vehicle {self.vehicle_id} discovered neighbor {neighbor_id}")
    
    def remove_stale_neighbors(self):
        """Remove neighbors that haven't been seen recently"""
        current_time = time.time()
        stale_neighbors = [
            vid for vid, neighbor in self.neighbors.items()
            if current_time - neighbor.last_seen > self.neighbor_timeout
        ]
        
        for vid in stale_neighbors:
            del self.neighbors[vid]
            logger.debug(f"Vehicle {self.vehicle_id} removed stale neighbor {vid}")
    
    def get_neighbors_in_range(self) -> List[str]:
        """Get list of neighbor IDs within communication range"""
        neighbors_in_range = []
        for neighbor_id, neighbor in self.neighbors.items():
            distance = self.position.distance_to(neighbor.position)
            if distance <= self.communication_range:
                neighbors_in_range.append(neighbor_id)
        return neighbors_in_range
    
    def receive_message(self, message: Message) -> bool:
        """Receive and process a message"""
        if message.message_id in self.received_messages:
            # Duplicate message, ignore
            return False
        
        if message.is_expired():
            # Expired message, ignore
            return False
        
        # Add to received messages
        self.received_messages.add(message.message_id)
        self.stats["messages_received"] += 1
        
        # Process message based on type
        if message.message_type == MessageType.BEACON:
            self._process_beacon(message)
        elif message.message_type == MessageType.EMERGENCY:
            self._process_emergency(message)
        elif message.message_type == MessageType.TRAFFIC:
            self._process_traffic(message)
        elif message.message_type == MessageType.ROUTE_REQUEST:
            self._process_route_request(message)
        elif message.message_type == MessageType.ROUTE_REPLY:
            self._process_route_reply(message)
        
        # Store in history
        self.message_history.append(message)
        
        # Forward if needed
        if message.is_broadcast() and message.hop_count < 5:
            self._forward_message(message)
        
        return True
    
    def _process_beacon(self, message: Message):
        """Process beacon message"""
        payload = message.payload
        self.add_neighbor(
            message.sender_id,
            message.position,
            payload.get("speed", 0.0),
            payload.get("direction", 0.0)
        )
    
    def _process_emergency(self, message: Message):
        """Process emergency message"""
        logger.warning(
            f"Vehicle {self.vehicle_id} received emergency message from {message.sender_id}: "
            f"{message.payload.get('description', 'Unknown emergency')}"
        )
    
    def _process_traffic(self, message: Message):
        """Process traffic information message"""
        logger.info(
            f"Vehicle {self.vehicle_id} received traffic info from {message.sender_id}"
        )
    
    def _process_route_request(self, message: Message):
        """Process route request message"""
        request_id = message.payload.get("request_id")
        destination = message.destination_id
        
        # Check if we have a route to destination
        if destination in self.route_table:
            route_entry = self.route_table[destination]
            if route_entry.is_valid:
                # Send route reply
                route = [self.vehicle_id, destination]
                reply = self._create_route_reply(message.sender_id, route, request_id)
                self.send_message(reply, message.sender_id)
        else:
            # Forward route request
            if message.hop_count < 10:
                message.increment_hop()
                self._forward_message(message)
    
    def _process_route_reply(self, message: Message):
        """Process route reply message"""
        route = message.payload.get("route", [])
        request_id = message.payload.get("request_id")
        
        if request_id in self.pending_requests:
            # Update route table
            if len(route) > 1:
                next_hop = route[1] if len(route) > 1 else route[0]
                self.route_table[message.sender_id] = RouteEntry(
                    destination=message.sender_id,
                    next_hop=next_hop,
                    hop_count=len(route) - 1,
                    sequence_number=0,
                    timestamp=time.time()
                )
                self.stats["routes_discovered"] += 1
                del self.pending_requests[request_id]
                logger.info(f"Vehicle {self.vehicle_id} discovered route to {message.sender_id}")
    
    def _forward_message(self, message: Message):
        """Forward message to neighbors"""
        message.increment_hop()
        neighbors = self.get_neighbors_in_range()
        
        for neighbor_id in neighbors:
            if neighbor_id != message.sender_id:
                # Add to forwarding queue
                self.message_queue.append((message, neighbor_id))
                self.stats["messages_forwarded"] += 1
    
    def send_message(self, message: Message, destination_id: Optional[str] = None):
        """Send message to destination"""
        if destination_id:
            message.destination_id = destination_id
        
        # Add to send queue
        self.message_queue.append((message, message.destination_id))
        self.stats["messages_sent"] += 1
        logger.debug(f"Vehicle {self.vehicle_id} sending message {message.message_id} to {message.destination_id}")
    
    def _create_route_reply(self, destination: str, route: List[str], request_id: str) -> Message:
        """Create route reply message"""
        from .message import MessageFactory
        return MessageFactory.create_route_reply(
            self.vehicle_id,
            destination,
            route,
            request_id
        )
    
    def discover_route(self, destination_id: str) -> bool:
        """Discover route to destination using AODV"""
        if destination_id in self.route_table:
            route_entry = self.route_table[destination_id]
            if route_entry.is_valid:
                return True
        
        # Send route request
        from .message import MessageFactory
        request_id = f"{self.vehicle_id}_{destination_id}_{int(time.time())}"
        route_request = MessageFactory.create_route_request(
            self.vehicle_id,
            destination_id,
            request_id
        )
        
        self.pending_requests[request_id] = time.time()
        self.send_message(route_request, "broadcast")
        
        return False
    
    def get_statistics(self) -> Dict:
        """Get vehicle statistics"""
        return {
            **self.stats,
            "neighbor_count": len(self.neighbors),
            "route_count": len(self.route_table),
            "queue_size": len(self.message_queue)
        }
    
    def cleanup(self):
        """Cleanup expired data"""
        # Remove stale neighbors
        self.remove_stale_neighbors()
        
        # Remove expired routes
        current_time = time.time()
        expired_routes = [
            dest for dest, route in self.route_table.items()
            if current_time - route.timestamp > 30.0
        ]
        for dest in expired_routes:
            del self.route_table[dest]
        
        # Remove old received messages (keep last 1000)
        if len(self.received_messages) > 1000:
            self.received_messages = set(list(self.received_messages)[-1000:])

