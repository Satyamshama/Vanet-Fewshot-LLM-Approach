"""
V2V (Vehicle-to-Vehicle) Communication Protocol
"""

import time
from typing import List, Optional
from ..core.message import Message, MessageType, Position
from ..core.vehicle import Vehicle
from ..utils.logger import get_logger

logger = get_logger(__name__)


class V2VProtocol:
    """V2V communication protocol implementation"""
    
    def __init__(self, communication_range: float = 300.0):
        self.communication_range = communication_range
        self.message_history: List[str] = []
        self.max_history_size = 1000
    
    def can_communicate(self, vehicle1: Vehicle, vehicle2: Vehicle) -> bool:
        """Check if two vehicles can communicate"""
        distance = vehicle1.position.distance_to(vehicle2.position)
        return distance <= self.communication_range
    
    def send_message(
        self,
        sender: Vehicle,
        message: Message,
        destination: Optional[Vehicle] = None
    ) -> bool:
        """Send message via V2V protocol"""
        if message.message_id in self.message_history:
            logger.warning(f"Duplicate message {message.message_id}")
            return False
        
        # Add to history
        self.message_history.append(message.message_id)
        if len(self.message_history) > self.max_history_size:
            self.message_history = self.message_history[-self.max_history_size:]
        
        # Send message
        if destination:
            if self.can_communicate(sender, destination):
                return destination.receive_message(message)
            else:
                logger.warning(f"Destination out of range for V2V communication")
                return False
        else:
            # Broadcast
            return self.broadcast_message(sender, message)
    
    def broadcast_message(self, sender: Vehicle, message: Message) -> bool:
        """Broadcast message to all neighbors"""
        neighbors = sender.get_neighbors_in_range()
        delivered = False
        
        for neighbor_id in neighbors:
            # Get neighbor vehicle (would need network reference in real implementation)
            # For now, just log
            logger.debug(f"Broadcasting message {message.message_id} to neighbor {neighbor_id}")
            delivered = True
        
        return delivered
    
    def forward_message(self, vehicle: Vehicle, message: Message) -> bool:
        """Forward message to next hop"""
        if message.is_expired():
            return False
        
        message.increment_hop()
        return self.broadcast_message(vehicle, message)

