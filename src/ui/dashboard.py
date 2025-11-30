import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from streamlit_folium import st_folium
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.utils.loader import load_data, preprocess_data
from src.ml.trainer import MLTrainer
from src.optimization.vrp import VRPSolver

st.set_page_config(layout="wide", page_title="Olist Route Optimizer")

@st.cache_resource
def get_data_and_model():
    with st.spinner("Downloading and processing Olist data... (This may take a minute)"):
        dfs = load_data()
        X, y, viz_data = preprocess_data(dfs)
    
    with st.spinner("Training ML Models..."):
        trainer = MLTrainer()
        results, y_test, y_pred, best_model_name = trainer.train_and_evaluate(X, y)
        
    return X, y, viz_data, trainer, results, y_test, y_pred, best_model_name

st.title("📦 E-Commerce Delivery Optimization (Olist Dataset)")

# Load Data & Train
try:
    X, y, df, trainer, results, y_test, y_pred, best_model_name = get_data_and_model()
    st.success("Data Loaded & Models Trained Successfully!")
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# --- ML Performance Section ---
st.header("📊 ML Performance Analysis")
with st.expander("Show Model Performance Details", expanded=True):
    st.markdown("Predicting **Delivery Duration** (days) based on distance, weight, freight value, etc.")
    
    # Metrics Table
    res_df = pd.DataFrame(results).T
    st.dataframe(res_df.style.highlight_max(axis=0, subset=['R2 Score'], color='lightgreen')
                             .highlight_min(axis=0, subset=['MSE', 'RMSE', 'MAE'], color='lightgreen'))
    
    st.markdown(f"### Best Model: **{best_model_name}**")
    
    # Advanced Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Actual vs Predicted")
        fig, ax = plt.subplots()
        sns.scatterplot(x=y_test, y=y_pred, alpha=0.5, ax=ax)
        # Perfect prediction line
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        ax.set_xlabel("Actual Duration (Days)")
        ax.set_ylabel("Predicted Duration (Days)")
        ax.set_title(f"Accuracy: {results[best_model_name]['R2 Score']:.2f} R2")
        st.pyplot(fig)
        
    with col2:
        st.subheader("Residuals Distribution")
        residuals = y_test - y_pred
        fig, ax = plt.subplots()
        sns.histplot(residuals, kde=True, ax=ax, color='purple')
        ax.set_xlabel("Residuals (Actual - Predicted)")
        ax.set_title("Error Distribution")
        st.pyplot(fig)

    st.info("Note: 'Linear Regression' is the baseline. 'Random Forest' and 'XGBoost' usually perform better due to non-linear relationships.")

# --- Route Optimization Section ---
st.markdown("---")
st.header("🚚 Route Optimization")
st.markdown("Optimizing last-mile delivery routes using **OR-Tools VRP Solver**.")

# Initialize session state for route solution if not exists
if 'route_solution' not in st.session_state:
    st.session_state.route_solution = None
if 'route_map_data' not in st.session_state:
    st.session_state.route_map_data = None

mode = st.radio("Select Mode", ["City-based (Dataset)", "Custom Upload"], horizontal=True)

if mode == "City-based (Dataset)":
    # Filter by City
    # Get top 20 cities by order count to avoid clutter
    top_cities = df['customer_city'].value_counts().head(20).index.tolist()
    selected_city = st.selectbox("Select Area (City)", top_cities)
    
    # Filter data for selected city
    city_orders = df[df['customer_city'] == selected_city].copy()
    
    st.info(f"Found {len(city_orders)} orders in {selected_city}.")
    
    # Fixed to 1 vehicle as per requirement
    num_vehicles = 1
    st.markdown(f"**Number of Vehicles:** {num_vehicles} (Fixed for Area-based Routing)")
    
    # Sample size slider
    max_orders = min(len(city_orders), 100)
    if max_orders < 10:
        st.warning("Not enough orders in this city for a meaningful demo.")
        sample_size = len(city_orders)
    else:
        sample_size = st.slider("Number of Orders to Route", 10, max_orders, min(20, max_orders))
    
    if st.button("Optimize Routes"):
        # Prepare Data
        sample_df = city_orders.head(sample_size)
        
        if len(sample_df) > 0:
            depot_loc = (sample_df.iloc[0]['cust_lat'], sample_df.iloc[0]['cust_lng'])
            locations = [depot_loc] + list(zip(sample_df['cust_lat'], sample_df['cust_lng']))
            
            solver = VRPSolver(num_vehicles=num_vehicles)
            solution = solver.solve(locations)
            
            if solution:
                # Store in session state
                st.session_state.route_solution = solution
                st.session_state.route_map_data = {
                    'type': 'city',
                    'depot': depot_loc,
                    'routes': solution['routes']
                }
            else:
                st.warning("No solution found.")
        else:
            st.warning("No orders found with valid location data.")

else: # Custom Upload
    st.markdown("Upload your own stops and define start/end points.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Start Point")
        start_lat = st.number_input("Start Latitude", value=-23.5505, format="%.6f")
        start_lon = st.number_input("Start Longitude", value=-46.6333, format="%.6f")
    with col2:
        st.subheader("End Point")
        end_lat = st.number_input("End Latitude", value=-23.5505, format="%.6f")
        end_lon = st.number_input("End Longitude", value=-46.6333, format="%.6f")
        
    uploaded_file = st.file_uploader("Upload Stops (CSV with 'lat', 'lon' columns)", type=["csv"])
    num_vehicles = st.number_input("Number of Vehicles", min_value=1, max_value=20, value=2)
    
    if st.button("Optimize Custom Routes"):
        if uploaded_file is not None:
            try:
                stops_df = pd.read_csv(uploaded_file)
                if 'lat' not in stops_df.columns or 'lon' not in stops_df.columns:
                    st.error("CSV must contain 'lat' and 'lon' columns.")
                else:
                    start_loc = (start_lat, start_lon)
                    end_loc = (end_lat, end_lon)
                    stops = list(zip(stops_df['lat'], stops_df['lon']))
                    
                    # Locations: Start + Stops + End
                    locations = [start_loc] + stops + [end_loc]
                    
                    solver = VRPSolver(num_vehicles=num_vehicles)
                    # Start is 0, End is last index
                    solution = solver.solve(locations, start_idx=0, end_idx=len(locations)-1)
                    
                    if solution:
                        # Store in session state
                        st.session_state.route_solution = solution
                        st.session_state.route_map_data = {
                            'type': 'custom',
                            'start': start_loc,
                            'end': end_loc,
                            'routes': solution['routes'],
                            'num_locations': len(locations)
                        }
                    else:
                        st.warning("No solution found.")
            except Exception as e:
                st.error(f"Error processing file: {e}")
        else:
            st.warning("Please upload a CSV file.")

# --- Display Results from Session State ---
if st.session_state.route_solution and st.session_state.route_map_data:
    solution = st.session_state.route_solution
    map_data = st.session_state.route_map_data
    
    st.markdown("### Optimization Results")
    st.metric("Total Distance", f"{solution['total_distance']/1000:.2f} km")
    
    # Map Generation
    from src.utils.route_helper import get_osrm_route
    
    if map_data['type'] == 'city':
        depot_loc = map_data['depot']
        m = folium.Map(location=depot_loc, zoom_start=12)
        folium.Marker(depot_loc, popup="Depot", icon=folium.Icon(color="black", icon="home")).add_to(m)
        
        color = 'blue'
        for route in map_data['routes']:
            # Draw segments between stops
            path_points = route['path']
            for i in range(len(path_points) - 1):
                p1 = (path_points[i]['lat'], path_points[i]['lon'])
                p2 = (path_points[i+1]['lat'], path_points[i+1]['lon'])
                
                # Get realistic path from OSRM
                segment_path, distance = get_osrm_route(p1, p2)
                
                folium.PolyLine(segment_path, color=color, weight=3, opacity=0.8, tooltip=f"{distance/1000:.2f} km").add_to(m)
            
            for p in route['path'][1:-1]:
                folium.CircleMarker(
                    location=(p['lat'], p['lon']),
                    radius=5,
                    color=color,
                    fill=True,
                    fill_color=color
                ).add_to(m)
                
    elif map_data['type'] == 'custom':
        start_loc = map_data['start']
        end_loc = map_data['end']
        m = folium.Map(location=start_loc, zoom_start=12)
        
        folium.Marker(start_loc, popup="Start", icon=folium.Icon(color="green", icon="play")).add_to(m)
        folium.Marker(end_loc, popup="End", icon=folium.Icon(color="red", icon="stop")).add_to(m)
        
        # Distinct colors for vehicles
        colors = ['blue', 'orange', 'purple', 'darkgreen', 'cadetblue', 'darkblue']
        
        for route in map_data['routes']:
            vehicle_id = route['vehicle_id']
            color = colors[vehicle_id % len(colors)]
            
            # Draw segments between stops
            path_points = route['path']
            for i in range(len(path_points) - 1):
                p1 = (path_points[i]['lat'], path_points[i]['lon'])
                p2 = (path_points[i+1]['lat'], path_points[i+1]['lon'])
                
                # Get realistic path and distance from OSRM
                segment_path, distance = get_osrm_route(p1, p2)
                
                # Tooltip with distance
                tooltip_text = f"Distance: {distance/1000:.2f} km"
                
                folium.PolyLine(
                    segment_path, 
                    color=color, 
                    weight=4, 
                    opacity=0.8,
                    tooltip=tooltip_text
                ).add_to(m)
            
            for p in route['path']:
                node_idx = p['node_idx']
                # Check if it's a stop (not start/end)
                # In custom mode, start is 0, end is num_locations-1
                if node_idx != 0 and node_idx != map_data['num_locations'] - 1:
                    folium.CircleMarker(
                        location=(p['lat'], p['lon']),
                        radius=6,
                        color='red', # All stops are red as requested
                        fill=True,
                        fill_color='red',
                        fill_opacity=1.0,
                        popup=f"Stop (Node {node_idx})"
                    ).add_to(m)

    st_folium(m, width=1200, height=600)
