"""
Message handling and types for VANET
"""

import json
import time
import uuid
from enum import Enum
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict


class MessageType(Enum):
    """Message types in VANET"""
    EMERGENCY = "emergency"
    TRAFFIC = "traffic"
    BEACON = "beacon"
    INFOTAINMENT = "infotainment"
    ROUTE_REQUEST = "route_request"
    ROUTE_REPLY = "route_reply"
    ROUTE_ERROR = "route_error"


class MessagePriority(Enum):
    """Message priority levels"""
    HIGH = 1
    MEDIUM = 2
    LOW = 3


@dataclass
class Position:
    """Geographic position"""
    latitude: float
    longitude: float
    altitude: float = 0.0
    
    def distance_to(self, other: 'Position') -> float:
        """Calculate distance to another position (Haversine formula)"""
        from math import radians, sin, cos, sqrt, atan2
        
        R = 6371000  # Earth radius in meters
        lat1, lon1 = radians(self.latitude), radians(self.longitude)
        lat2, lon2 = radians(other.latitude), radians(other.longitude)
        
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * atan2(sqrt(a), sqrt(1-a))
        
        return R * c


@dataclass
class Message:
    """VANET message structure"""
    message_id: str
    message_type: MessageType
    sender_id: str
    destination_id: str  # "broadcast" for broadcast messages
    timestamp: float
    position: Position
    payload: Dict[str, Any]
    ttl: float
    hop_count: int = 0
    signature: Optional[str] = None
    priority: MessagePriority = MessagePriority.MEDIUM
    
    def __post_init__(self):
        """Initialize message after creation"""
        if self.message_type == MessageType.EMERGENCY:
            self.priority = MessagePriority.HIGH
            self.ttl = min(self.ttl, 5.0)  # Shorter TTL for emergency
        elif self.message_type == MessageType.BEACON:
            self.priority = MessagePriority.LOW
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert message to dictionary"""
        data = asdict(self)
        data['message_type'] = self.message_type.value
        data['priority'] = self.priority.value
        data['position'] = asdict(self.position)
        return data
    
    def to_json(self) -> str:
        """Convert message to JSON string"""
        return json.dumps(self.to_dict())
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Message':
        """Create message from dictionary"""
        data['message_type'] = MessageType(data['message_type'])
        data['priority'] = MessagePriority(data['priority'])
        data['position'] = Position(**data['position'])
        return cls(**data)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'Message':
        """Create message from JSON string"""
        return cls.from_dict(json.loads(json_str))
    
    def is_expired(self) -> bool:
        """Check if message has expired"""
        current_time = time.time()
        return (current_time - self.timestamp) > self.ttl
    
    def increment_hop(self):
        """Increment hop count"""
        self.hop_count += 1
    
    def is_broadcast(self) -> bool:
        """Check if message is a broadcast"""
        return self.destination_id == "broadcast"


class MessageFactory:
    """Factory for creating different message types"""
    
    @staticmethod
    def create_emergency_message(
        sender_id: str,
        position: Position,
        emergency_type: str,
        description: str
    ) -> Message:
        """Create an emergency message"""
        return Message(
            message_id=str(uuid.uuid4()),
            message_type=MessageType.EMERGENCY,
            sender_id=sender_id,
            destination_id="broadcast",
            timestamp=time.time(),
            position=position,
            payload={
                "emergency_type": emergency_type,
                "description": description,
                "severity": "high"
            },
            ttl=5.0,
            priority=MessagePriority.HIGH
        )
    
    @staticmethod
    def create_traffic_message(
        sender_id: str,
        position: Position,
        traffic_info: Dict[str, Any]
    ) -> Message:
        """Create a traffic information message"""
        return Message(
            message_id=str(uuid.uuid4()),
            message_type=MessageType.TRAFFIC,
            sender_id=sender_id,
            destination_id="broadcast",
            timestamp=time.time(),
            position=position,
            payload=traffic_info,
            ttl=30.0,
            priority=MessagePriority.MEDIUM
        )
    
    @staticmethod
    def create_beacon_message(
        sender_id: str,
        position: Position,
        speed: float,
        direction: float
    ) -> Message:
        """Create a beacon message"""
        return Message(
            message_id=str(uuid.uuid4()),
            message_type=MessageType.BEACON,
            sender_id=sender_id,
            destination_id="broadcast",
            timestamp=time.time(),
            position=position,
            payload={
                "speed": speed,
                "direction": direction,
                "status": "normal"
            },
            ttl=2.0,
            priority=MessagePriority.LOW
        )
    
    @staticmethod
    def create_route_request(
        sender_id: str,
        destination_id: str,
        request_id: str
    ) -> Message:
        """Create a route request message"""
        return Message(
            message_id=request_id,
            message_type=MessageType.ROUTE_REQUEST,
            sender_id=sender_id,
            destination_id=destination_id,
            timestamp=time.time(),
            position=Position(0, 0),  # Not used for route requests
            payload={"request_id": request_id},
            ttl=10.0,
            priority=MessagePriority.MEDIUM
        )
    
    @staticmethod
    def create_route_reply(
        sender_id: str,
        destination_id: str,
        route: list,
        request_id: str
    ) -> Message:
        """Create a route reply message"""
        return Message(
            message_id=str(uuid.uuid4()),
            message_type=MessageType.ROUTE_REPLY,
            sender_id=sender_id,
            destination_id=destination_id,
            timestamp=time.time(),
            position=Position(0, 0),
            payload={
                "route": route,
                "request_id": request_id
            },
            ttl=10.0,
            priority=MessagePriority.MEDIUM
        )

