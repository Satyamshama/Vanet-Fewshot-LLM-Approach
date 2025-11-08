"""
Main application entry point for VANET
"""

import asyncio
import time
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.network import Network
from src.core.vehicle import Vehicle
from src.core.rsu import RSU
from src.core.message import Position, MessageFactory
from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class VANETSimulator:
    """VANET simulator"""
    
    def __init__(self, config_file: str = "config/default_config.json"):
        self.config = Config(config_file)
        self.network = Network()
        self.running = False
        self.simulation_time = 0.0
        
        # Load configuration
        self.communication_range = self.config.get("network.communication_range", 300.0)
        self.beacon_interval = self.config.get("network.beacon_interval", 1.0)
        self.simulation_duration = self.config.get("simulation.simulation_time", 100.0)
    
    def initialize_network(self):
        """Initialize network with vehicles and RSUs"""
        logger.info("Initializing VANET network...")
        
        # Create sample vehicles
        vehicle_count = self.config.get("simulation.vehicle_count", 10)
        for i in range(vehicle_count):
            vehicle_id = f"V{i+1}"
            position = Position(
                latitude=40.0 + (i * 0.01),
                longitude=-74.0 + (i * 0.01),
                altitude=0.0
            )
            vehicle = Vehicle(
                vehicle_id=vehicle_id,
                initial_position=position,
                communication_range=self.communication_range
            )
            self.network.add_vehicle(vehicle)
        
        # Create sample RSUs
        rsu_count = self.config.get("simulation.rsu_count", 2)
        for i in range(rsu_count):
            rsu_id = f"RSU{i+1}"
            position = Position(
                latitude=40.0 + (i * 0.05),
                longitude=-74.0 + (i * 0.05),
                altitude=0.0
            )
            rsu = RSU(
                rsu_id=rsu_id,
                position=position,
                coverage_radius=500.0
            )
            self.network.add_rsu(rsu)
        
        logger.info(f"Network initialized with {vehicle_count} vehicles and {rsu_count} RSUs")
    
    async def run_simulation(self):
        """Run VANET simulation"""
        logger.info("Starting VANET simulation...")
        self.running = True
        start_time = time.time()
        last_beacon_time = 0.0
        
        while self.running and self.simulation_time < self.simulation_duration:
            current_time = time.time()
            self.simulation_time = current_time - start_time
            
            # Update network topology
            self.network.update_network_topology()
            
            # Send beacon messages
            if current_time - last_beacon_time >= self.beacon_interval:
                await self._send_beacon_messages()
                last_beacon_time = current_time
            
            # Process message queues
            await self._process_message_queues()
            
            # Cleanup
            if int(self.simulation_time) % 5 == 0:
                self.network.cleanup()
            
            # Print statistics periodically
            if int(self.simulation_time) % 10 == 0:
                stats = self.network.get_network_statistics()
                logger.info(f"Simulation time: {self.simulation_time:.1f}s - Stats: {stats}")
            
            await asyncio.sleep(0.1)
        
        logger.info("Simulation completed")
        self._print_final_statistics()
    
    async def _send_beacon_messages(self):
        """Send beacon messages from all vehicles"""
        for vehicle in self.network.vehicles.values():
            beacon = MessageFactory.create_beacon_message(
                vehicle.vehicle_id,
                vehicle.position,
                vehicle.speed,
                vehicle.direction
            )
            
            # Broadcast to neighbors
            neighbors = vehicle.get_neighbors_in_range()
            for neighbor_id in neighbors:
                neighbor = self.network.get_vehicle(neighbor_id)
                if neighbor:
                    neighbor.receive_message(beacon)
    
    async def _process_message_queues(self):
        """Process message queues for all vehicles"""
        for vehicle in self.network.vehicles.values():
            while vehicle.message_queue:
                message, destination = vehicle.message_queue.popleft()
                self.network.deliver_message(message, vehicle.vehicle_id)
    
    def _print_final_statistics(self):
        """Print final simulation statistics"""
        logger.info("=" * 50)
        logger.info("Final Simulation Statistics")
        logger.info("=" * 50)
        
        network_stats = self.network.get_network_statistics()
        for key, value in network_stats.items():
            logger.info(f"{key}: {value}")
        
        logger.info("=" * 50)


def main():
    """Main function"""
    try:
        simulator = VANETSimulator()
        simulator.initialize_network()
        
        # Run simulation
        asyncio.run(simulator.run_simulation())
        
    except KeyboardInterrupt:
        logger.info("Simulation interrupted by user")
    except Exception as e:
        logger.error(f"Error running simulation: {e}", exc_info=True)


if __name__ == "__main__":
    main()

