"""
Tests for Vehicle class
"""

import pytest
from src.core.vehicle import Vehicle
from src.core.message import Position, MessageType, MessageFactory


def test_vehicle_creation():
    """Test vehicle creation"""
    position = Position(40.0, -74.0)
    vehicle = Vehicle("V1", position)
    
    assert vehicle.vehicle_id == "V1"
    assert vehicle.position == position
    assert len(vehicle.neighbors) == 0


def test_neighbor_management():
    """Test neighbor management"""
    vehicle1 = Vehicle("V1", Position(40.0, -74.0))
    vehicle2 = Vehicle("V2", Position(40.001, -74.001))
    
    vehicle1.add_neighbor("V2", vehicle2.position, 60.0, 0.0)
    
    assert "V2" in vehicle1.neighbors
    assert vehicle1.neighbors["V2"].speed == 60.0


def test_message_reception():
    """Test message reception"""
    vehicle = Vehicle("V1", Position(40.0, -74.0))
    sender_position = Position(40.001, -74.001)
    
    message = MessageFactory.create_beacon_message(
        "V2",
        sender_position,
        60.0,
        0.0
    )
    
    result = vehicle.receive_message(message)
    assert result == True
    assert vehicle.stats["messages_received"] == 1


def test_emergency_message():
    """Test emergency message handling"""
    vehicle = Vehicle("V1", Position(40.0, -74.0))
    
    emergency = MessageFactory.create_emergency_message(
        "V2",
        Position(40.001, -74.001),
        "accident",
        "Major accident on highway"
    )
    
    vehicle.receive_message(emergency)
    assert vehicle.stats["messages_received"] == 1

