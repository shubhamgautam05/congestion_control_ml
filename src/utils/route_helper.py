import requests
import polyline

def get_osrm_route(from_coord, to_coord):
    """
    Fetch route geometry from OSRM.
    from_coord: (lat, lon)
    to_coord: (lat, lon)
    Returns: Tuple (path, distance_meters)
    path: List of (lat, lon) tuples.
    distance_meters: float
    """
    # OSRM expects lon,lat
    start = f"{from_coord[1]},{from_coord[0]}"
    end = f"{to_coord[1]},{to_coord[0]}"
    
    url = f"http://router.project-osrm.org/route/v1/driving/{start};{end}?overview=full&geometries=polyline"
    
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if data['code'] == 'Ok' and len(data['routes']) > 0:
                # Decode polyline
                encoded_geometry = data['routes'][0]['geometry']
                distance = data['routes'][0]['distance']
                return polyline.decode(encoded_geometry), distance
    except Exception as e:
        print(f"Error fetching OSRM route: {e}")
    
    # Fallback to straight line if API fails
    # Calculate simple distance for fallback? Or just return 0
    return [from_coord, to_coord], 0.0
