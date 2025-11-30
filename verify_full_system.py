from src.utils.loader import load_data, preprocess_data
from src.ml.trainer import MLTrainer
from src.optimization.vrp import VRPSolver

def verify_system():
    print("1. Loading Data...")
    dfs = load_data()
    X, y, viz_data = preprocess_data(dfs)
    print(f"   Data Loaded. Shape: {X.shape}")
    
    print("\n2. Training Models...")
    trainer = MLTrainer()
    results = trainer.train_and_evaluate(X, y)
    print("   Results:")
    for name, metrics in results.items():
        print(f"   - {name}: R2={metrics['R2 Score']:.4f}, RMSE={metrics['RMSE']:.4f}")
        
    print("\n3. Testing Optimization...")
    # Mock locations (Lat, Lon)
    locations = [
        (40.7128, -74.0060), # Depot
        (40.7138, -74.0070),
        (40.7148, -74.0080),
        (40.7158, -74.0090)
    ]
    solver = VRPSolver(num_vehicles=1)
    solution = solver.solve(locations)
    
    if solution:
        print(f"   Optimization Success. Total Dist: {solution['total_distance']}m")
        print(f"   Routes: {len(solution['routes'])}")
    else:
        print("   Optimization Failed.")
        
    print("\nVerification Complete!")

if __name__ == "__main__":
    verify_system()
