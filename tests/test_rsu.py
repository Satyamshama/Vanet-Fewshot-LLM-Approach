"""
Tests for RSU class
"""

import pytest
from src.core.rsu import RSU
from src.core.message import Position, MessageFactory


def test_rsu_creation():
    """Test RSU creation"""
    position = Position(40.0, -74.0)
    rsu = RSU("RSU1", position)
    
    assert rsu.rsu_id == "RSU1"
    assert rsu.position == position
    assert len(rsu.registered_vehicles) == 0


def test_vehicle_registration():
    """Test vehicle registration"""
    rsu = RSU("RSU1", Position(40.0, -74.0), coverage_radius=500.0)
    vehicle_position = Position(40.001, -74.001)  # Within range
    
    result = rsu.register_vehicle("V1", vehicle_position)
    assert result == True
    assert "V1" in rsu.registered_vehicles


def test_vehicle_out_of_range():
    """Test vehicle registration out of range"""
    rsu = RSU("RSU1", Position(40.0, -74.0), coverage_radius=100.0)
    vehicle_position = Position(41.0, -75.0)  # Out of range
    
    result = rsu.register_vehicle("V1", vehicle_position)
    assert result == False
    assert "V1" not in rsu.registered_vehicles


def test_message_processing():
    """Test message processing by RSU"""
    rsu = RSU("RSU1", Position(40.0, -74.0))
    vehicle_position = Position(40.001, -74.001)
    
    message = MessageFactory.create_traffic_message(
        "V1",
        vehicle_position,
        {"traffic": "heavy", "speed": 30}
    )
    
    result = rsu.receive_message(message, "V1")
    assert "V1" in rsu.registered_vehicles
    assert len(rsu.traffic_info) > 0

