from src.optimization.vrp import VRPSolver

def test_custom_route():
    solver = VRPSolver(num_vehicles=2)
    
    # Start: (0, 0)
    # End: (0.1, 0.1) - small distance to make it realistic for lat/lon
    # Stops: (0.01, 0.01), (0.02, 0.02), (0.08, 0.08), (0.09, 0.09)
    
    start_loc = (0.0, 0.0)
    end_loc = (0.1, 0.1)
    stops = [
        (0.01, 0.01),
        (0.02, 0.02),
        (0.08, 0.08),
        (0.09, 0.09)
    ]
    
    locations = [start_loc] + stops + [end_loc]
    # Start is 0, End is 5
    
    print(f"Testing with {len(locations)} locations.")
    print(f"Start Index: 0, End Index: 5")
    
    solution = solver.solve(locations, start_idx=0, end_idx=5)
    
    if solution:
        print("Solution found!")
        print(f"Total Distance: {solution['total_distance']}")
        for route in solution['routes']:
            print(f"Vehicle {route['vehicle_id']}:")
            path_indices = [p['node_idx'] for p in route['path']]
            print(f"  Path: {path_indices}")
            
            # Check if start and end are correct
            if path_indices[0] != 0:
                print("  ERROR: Route does not start at 0")
            if path_indices[-1] != 5:
                print("  ERROR: Route does not end at 5")
    else:
        print("No solution found.")

if __name__ == "__main__":
    test_custom_route()
