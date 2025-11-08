"""
Network simulator for VANET
"""

import asyncio
import random
import time
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.network import Network
from src.core.vehicle import Vehicle
from src.core.rsu import RSU
from src.core.message import Position, MessageFactory
from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class NetworkSimulator:
    """Network simulator for VANET"""
    
    def __init__(self, config_file: str = "config/default_config.json"):
        self.config = Config(config_file)
        self.network = Network()
        self.simulation_time = 0.0
        
        # Configuration
        self.vehicle_count = self.config.get("simulation.vehicle_count", 20)
        self.rsu_count = self.config.get("simulation.rsu_count", 3)
        self.communication_range = self.config.get("network.communication_range", 300.0)
        self.beacon_interval = self.config.get("network.beacon_interval", 1.0)
        self.simulation_duration = self.config.get("simulation.simulation_time", 60.0)
    
    def create_scenario(self, scenario_type: str = "urban"):
        """Create simulation scenario"""
        logger.info(f"Creating {scenario_type} scenario...")
        
        if scenario_type == "urban":
            self._create_urban_scenario()
        elif scenario_type == "highway":
            self._create_highway_scenario()
        elif scenario_type == "intersection":
            self._create_intersection_scenario()
        else:
            self._create_urban_scenario()
    
    def _create_urban_scenario(self):
        """Create urban scenario"""
        # Create vehicles in urban area
        center_lat, center_lon = 40.0, -74.0
        radius = 0.1  # ~11km radius
        
        for i in range(self.vehicle_count):
            vehicle_id = f"V{i+1}"
            lat = center_lat + random.uniform(-radius, radius)
            lon = center_lon + random.uniform(-radius, radius)
            
            vehicle = Vehicle(
                vehicle_id=vehicle_id,
                initial_position=Position(lat, lon),
                communication_range=self.communication_range,
                speed=random.uniform(20, 60),
                direction=random.uniform(0, 360)
            )
            self.network.add_vehicle(vehicle)
        
        # Create RSUs at key locations
        for i in range(self.rsu_count):
            rsu_id = f"RSU{i+1}"
            lat = center_lat + random.uniform(-radius/2, radius/2)
            lon = center_lon + random.uniform(-radius/2, radius/2)
            
            rsu = RSU(rsu_id, Position(lat, lon), coverage_radius=500.0)
            self.network.add_rsu(rsu)
    
    def _create_highway_scenario(self):
        """Create highway scenario"""
        # Create vehicles along highway
        base_lat, base_lon = 40.0, -74.0
        
        for i in range(self.vehicle_count):
            vehicle_id = f"V{i+1}"
            lat = base_lat + (i * 0.01)
            lon = base_lon
            
            vehicle = Vehicle(
                vehicle_id=vehicle_id,
                initial_position=Position(lat, lon),
                communication_range=self.communication_range,
                speed=random.uniform(80, 120),
                direction=0.0  # All going same direction
            )
            self.network.add_vehicle(vehicle)
        
        # Create RSUs along highway
        for i in range(self.rsu_count):
            rsu_id = f"RSU{i+1}"
            lat = base_lat + (i * 0.1)
            lon = base_lon
            
            rsu = RSU(rsu_id, Position(lat, lon), coverage_radius=1000.0)
            self.network.add_rsu(rsu)
    
    def _create_intersection_scenario(self):
        """Create intersection scenario"""
        intersection_lat, intersection_lon = 40.0, -74.0
        
        # Create vehicles approaching intersection from different directions
        vehicles_per_direction = self.vehicle_count // 4
        
        for direction in range(4):
            for i in range(vehicles_per_direction):
                vehicle_id = f"V{direction*vehicles_per_direction + i + 1}"
                angle = direction * 90
                distance = random.uniform(0.01, 0.05)
                
                lat = intersection_lat + distance * (1 if direction < 2 else -1)
                lon = intersection_lon + distance * (1 if direction % 2 == 0 else -1)
                
                vehicle = Vehicle(
                    vehicle_id=vehicle_id,
                    initial_position=Position(lat, lon),
                    communication_range=self.communication_range,
                    speed=random.uniform(30, 50),
                    direction=angle
                )
                self.network.add_vehicle(vehicle)
        
        # Create RSU at intersection
        rsu = RSU("RSU1", Position(intersection_lat, intersection_lon), coverage_radius=300.0)
        self.network.add_rsu(rsu)
    
    async def run_simulation(self):
        """Run simulation"""
        logger.info("Starting network simulation...")
        start_time = time.time()
        last_beacon_time = 0.0
        last_emergency_time = 0.0
        
        while self.simulation_time < self.simulation_duration:
            current_time = time.time()
            self.simulation_time = current_time - start_time
            
            # Update network topology
            self.network.update_network_topology()
            
            # Send beacon messages
            if current_time - last_beacon_time >= self.beacon_interval:
                await self._send_beacon_messages()
                last_beacon_time = current_time
            
            # Send emergency message occasionally
            if current_time - last_emergency_time >= 10.0:
                await self._send_emergency_message()
                last_emergency_time = current_time
            
            # Process messages
            await self._process_messages()
            
            # Print statistics
            if int(self.simulation_time) % 10 == 0:
                stats = self.network.get_network_statistics()
                logger.info(f"Time: {self.simulation_time:.1f}s - {stats}")
            
            await asyncio.sleep(0.1)
        
        logger.info("Simulation completed")
        self._print_statistics()
    
    async def _send_beacon_messages(self):
        """Send beacon messages"""
        for vehicle in self.network.vehicles.values():
            beacon = MessageFactory.create_beacon_message(
                vehicle.vehicle_id,
                vehicle.position,
                vehicle.speed,
                vehicle.direction
            )
            
            # Deliver to neighbors
            neighbors = vehicle.get_neighbors_in_range()
            for neighbor_id in neighbors:
                neighbor = self.network.get_vehicle(neighbor_id)
                if neighbor:
                    neighbor.receive_message(beacon)
    
    async def _send_emergency_message(self):
        """Send emergency message from random vehicle"""
        if not self.network.vehicles:
            return
        
        vehicle = random.choice(list(self.network.vehicles.values()))
        emergency = MessageFactory.create_emergency_message(
            vehicle.vehicle_id,
            vehicle.position,
            "accident",
            "Emergency situation detected"
        )
        
        self.network.deliver_message(emergency, vehicle.vehicle_id)
        logger.warning(f"Emergency message sent from {vehicle.vehicle_id}")
    
    async def _process_messages(self):
        """Process message queues"""
        for vehicle in self.network.vehicles.values():
            while vehicle.message_queue:
                message, destination = vehicle.message_queue.popleft()
                self.network.deliver_message(message, vehicle.vehicle_id)
    
    def _print_statistics(self):
        """Print final statistics"""
        logger.info("=" * 60)
        logger.info("Simulation Statistics")
        logger.info("=" * 60)
        
        stats = self.network.get_network_statistics()
        for key, value in stats.items():
            logger.info(f"{key}: {value}")
        
        logger.info("=" * 60)


def main():
    """Main function"""
    simulator = NetworkSimulator()
    
    # Create scenario
    scenario = "urban"  # Can be "urban", "highway", or "intersection"
    simulator.create_scenario(scenario)
    
    # Run simulation
    try:
        asyncio.run(simulator.run_simulation())
    except KeyboardInterrupt:
        logger.info("Simulation interrupted")


if __name__ == "__main__":
    main()

