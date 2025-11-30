import pandas as pd
import io
import requests
import os

BASE_URL = "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets"

FILES = {
    "orders": "olist_orders_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv"
}

def load_data(data_dir="data"):
    """Downloads and loads Olist data."""
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    
    dfs = {}
    for name, filename in FILES.items():
        path = os.path.join(data_dir, filename)
        if os.path.exists(path):
            print(f"Loading {name} from local...")
            dfs[name] = pd.read_csv(path)
        else:
            print(f"Downloading {name}...")
            url = f"{BASE_URL}/{filename}"
            response = requests.get(url)
            response.raise_for_status()
            dfs[name] = pd.read_csv(io.StringIO(response.text))
            dfs[name].to_csv(path, index=False)
            
    return dfs

def preprocess_data(dfs):
    """Prepares data for ML model."""
    orders = dfs['orders']
    items = dfs['order_items']
    products = dfs['products']
    customers = dfs['customers']
    geolocation = dfs['geolocation']
    sellers = dfs['sellers']

    # 1. Merge Data
    # Orders + Items
    df = orders.merge(items, on='order_id')
    # + Products
    df = df.merge(products, on='product_id')
    # + Customers
    df = df.merge(customers, on='customer_id')
    # + Sellers
    df = df.merge(sellers, on='seller_id')

    # 2. Filter for delivered orders
    df = df[df['order_status'] == 'delivered'].copy()

    # 3. Calculate Delivery Duration (Target)
    df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
    df['order_delivered_customer_date'] = pd.to_datetime(df['order_delivered_customer_date'])
    df['delivery_duration'] = (df['order_delivered_customer_date'] - df['order_purchase_timestamp']).dt.days

    # 4. Feature Engineering
    # Geolocation aggregation (mean lat/lon per zip)
    geo_agg = geolocation.groupby('geolocation_zip_code_prefix')[['geolocation_lat', 'geolocation_lng']].mean().reset_index()
    
    # Merge Customer Geo
    df = df.merge(geo_agg, left_on='customer_zip_code_prefix', right_on='geolocation_zip_code_prefix', how='left')
    df.rename(columns={'geolocation_lat': 'cust_lat', 'geolocation_lng': 'cust_lng'}, inplace=True)
    
    # Merge Seller Geo
    df = df.merge(geo_agg, left_on='seller_zip_code_prefix', right_on='geolocation_zip_code_prefix', how='left', suffixes=('', '_seller'))
    df.rename(columns={'geolocation_lat': 'seller_lat', 'geolocation_lng': 'seller_lng'}, inplace=True)

    # Drop rows with missing geo
    df.dropna(subset=['cust_lat', 'cust_lng', 'seller_lat', 'seller_lng', 'delivery_duration', 'product_weight_g'], inplace=True)

    # Calculate Distance (Haversine) - Simple approx
    # We can use a library or simple formula. Let's use simple euclidean on lat/lon for speed/demo or geopy if installed.
    # Using simple approximation for feature:
    df['distance'] = ((df['cust_lat'] - df['seller_lat'])**2 + (df['cust_lng'] - df['seller_lng'])**2)**0.5

    # Select Features
    features = ['product_weight_g', 'product_volume_cm3', 'price', 'freight_value', 'distance']
    # Create volume if not exists
    if 'product_volume_cm3' not in df.columns:
         df['product_volume_cm3'] = df['product_length_cm'] * df['product_height_cm'] * df['product_width_cm']
    
    X = df[features]
    y = df['delivery_duration']
    
    # Return full df for dashboard filtering
    return X, y, df
