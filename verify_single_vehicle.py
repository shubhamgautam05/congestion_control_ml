import sys
import os
import pandas as pd

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from utils.loader import load_data, preprocess_data
from optimization.vrp import VRPSolver

def verify_single_vehicle_routing():
    print("1. Loading and Preprocessing Data...")
    dfs = load_data()
    X, y, df = preprocess_data(dfs)
    
    print(f"   Data loaded. Shape: {df.shape}")
    if 'customer_city' not in df.columns:
        print("   ERROR: 'customer_city' column missing!")
        return
    
    print("2. Testing City Filtering...")
    top_city = df['customer_city'].value_counts().idxmax()
    print(f"   Top City: {top_city}")
    
    city_orders = df[df['customer_city'] == top_city].copy()
    print(f"   Orders in {top_city}: {len(city_orders)}")
    
    if len(city_orders) == 0:
        print("   ERROR: No orders found for top city!")
        return

    print("3. Testing VRP Solver with Single Vehicle...")
    sample_size = min(20, len(city_orders))
    sample_df = city_orders.head(sample_size)
    
    depot_loc = (sample_df.iloc[0]['cust_lat'], sample_df.iloc[0]['cust_lng'])
    locations = [depot_loc] + list(zip(sample_df['cust_lat'], sample_df['cust_lng']))
    
    solver = VRPSolver(num_vehicles=1)
    solution = solver.solve(locations)
    
    if solution:
        print("   Solution found!")
        print(f"   Total Distance: {solution['total_distance']} meters")
        print(f"   Number of Routes: {len(solution['routes'])}")
        if len(solution['routes']) == 1:
            print("   SUCCESS: Exactly one route generated.")
        else:
            print(f"   WARNING: Generated {len(solution['routes'])} routes, expected 1.")
    else:
        print("   ERROR: No solution found.")

if __name__ == "__main__":
    verify_single_vehicle_routing()
