from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
import numpy as np
from geopy.distance import geodesic

class VRPSolver:
    def __init__(self, num_vehicles=5, depot_idx=0):
        self.num_vehicles = num_vehicles
        self.depot_idx = depot_idx

    def create_distance_matrix(self, locations):
        """Calculates distance matrix for a list of (lat, lon) tuples."""
        size = len(locations)
        matrix = np.zeros((size, size))
        for i in range(size):
            for j in range(size):
                if i == j:
                    matrix[i][j] = 0
                else:
                    # Return distance in meters
                    matrix[i][j] = int(geodesic(locations[i], locations[j]).meters)
        return matrix

    def solve(self, locations, start_idx=0, end_idx=None):
        """
        locations: List of (lat, lon) tuples.
        start_idx: Index of the starting node (default 0).
        end_idx: Index of the ending node. If None, defaults to start_idx (closed loop).
        """
        if len(locations) < 2:
            return None

        if end_idx is None:
            end_idx = start_idx

        distance_matrix = self.create_distance_matrix(locations)
        
        if start_idx == end_idx:
            manager = pywrapcp.RoutingIndexManager(len(locations), self.num_vehicles, start_idx)
        else:
            starts = [start_idx] * self.num_vehicles
            ends = [end_idx] * self.num_vehicles
            manager = pywrapcp.RoutingIndexManager(len(locations), self.num_vehicles, starts, ends)

        routing = pywrapcp.RoutingModel(manager)

        def distance_callback(from_index, to_index):
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
            return int(distance_matrix[from_node][to_node])

        transit_callback_index = routing.RegisterTransitCallback(distance_callback)
        routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

        search_parameters = pywrapcp.DefaultRoutingSearchParameters()
        search_parameters.first_solution_strategy = (
            routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        )

        solution = routing.SolveWithParameters(search_parameters)

        if solution:
            return self._format_solution(manager, routing, solution, locations)
        return None

    def _format_solution(self, manager, routing, solution, locations):
        routes = []
        total_distance = 0
        
        for vehicle_id in range(self.num_vehicles):
            index = routing.Start(vehicle_id)
            route = []
            route_dist = 0
            
            while not routing.IsEnd(index):
                node_index = manager.IndexToNode(index)
                route.append({
                    "node_idx": node_index,
                    "lat": locations[node_index][0],
                    "lon": locations[node_index][1]
                })
                previous_index = index
                index = solution.Value(routing.NextVar(index))
                route_dist += routing.GetArcCostForVehicle(previous_index, index, vehicle_id)
            
            # Add end point (depot)
            node_index = manager.IndexToNode(index)
            route.append({
                "node_idx": node_index,
                "lat": locations[node_index][0],
                "lon": locations[node_index][1]
            })
            
            if len(route) > 2: # Only include active routes
                routes.append({
                    "vehicle_id": vehicle_id,
                    "path": route,
                    "distance": route_dist
                })
                total_distance += route_dist
                
        return {"routes": routes, "total_distance": total_distance}
