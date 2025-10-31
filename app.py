# app.py
from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from math import radians, sin, cos, sqrt, atan2

app = Flask(__name__)

# ---- Load dataset ----
DATA_PATH = "data/waste_data.csv"
data = pd.read_csv(DATA_PATH)

# ---- Train a lightweight model (Green AI) ----
feature_cols = ['temperature', 'humidity', 'last_collected_days_ago']
X = data[feature_cols]
y = data['current_fill_level']
model = LinearRegression()
model.fit(X, y)

# ---- Haversine distance (km) ----
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0  # Earth radius in km
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    return R * c

# ---- Nearest neighbor route for a list of bins (DataFrame with lat/lon & bin_id) ----
def nearest_neighbor_route(df):
    if df.shape[0] == 0:
        return [], 0.0
    # start from the first bin in df
    remaining = df.copy().reset_index(drop=True)
    route = []
    total_distance = 0.0
    current_idx = 0
    route.append(int(remaining.loc[current_idx, 'bin_id']))
    while remaining.shape[0] > 1:
        # compute distances from current to all others
        cur = remaining.loc[current_idx]
        dists = remaining.apply(
            lambda r: haversine(cur['latitude'], cur['longitude'], r['latitude'], r['longitude']), axis=1)
        # set current point distance to large so it's not chosen
        dists[current_idx] = float('inf')
        next_idx = int(dists.idxmin())
        total_distance += float(dists[next_idx])
        route.append(int(remaining.loc[next_idx, 'bin_id']))
        # drop current row and reset index; set new current to index 0
        remaining = remaining.drop(index=current_idx).reset_index(drop=True)
        current_idx = 0  # start from new head
    return route, round(total_distance, 3)

# ---- Routes ----
@app.route('/')
def index():
    # show current bin data on home
    bins = data.to_dict(orient='records')
    return render_template('index.html', bins=bins)

@app.route('/predict', methods=['POST'])
def predict():
    # Inputs from form (used to demonstrate single-sample prediction)
    temp = float(request.form.get('temperature', 30.0))
    hum = float(request.form.get('humidity', 60.0))
    days = float(request.form.get('days', 1.0))
    pred_single = model.predict([[temp, hum, days]])[0]

    # Predict for all bins (to decide which need collection)
    df = data.copy()
    df['predicted_fill'] = model.predict(df[feature_cols])
    # bins needing collection threshold (>= 70%)
    threshold = 70.0
    full_bins = df[df['predicted_fill'] >= threshold].reset_index(drop=True)

    # If fewer than 2 bins, routing is trivial
    if full_bins.shape[0] >= 2:
        route, dist_km = nearest_neighbor_route(full_bins[['bin_id', 'latitude', 'longitude']])
    elif full_bins.shape[0] == 1:
        route = [int(full_bins.loc[0, 'bin_id'])]
        dist_km = 0.0
    else:
        route = []
        dist_km = 0.0

    # Estimate fuel saved vs naive route (naive: visit all bins sorted by id)
    # For demonstration, baseline route distance = visit all bins that are currently full (>50% cur)
    naive_bins = data[data['current_fill_level'] >= 50].reset_index(drop=True)
    if naive_bins.shape[0] >= 2:
        naive_route, naive_dist = nearest_neighbor_route(naive_bins[['bin_id','latitude','longitude']])
    else:
        naive_dist = 0.0

    fuel_kmpl = 8.0  # assume 8 km per liter (example)
    fuel_saved_l = max(0.0, (naive_dist - dist_km) / fuel_kmpl)
    co2_per_l = 2.31  # kg CO2 per liter diesel
    co2_saved = round(fuel_saved_l * co2_per_l, 3)

    return render_template('result.html',
                           pred_single=round(pred_single, 2),
                           threshold=threshold,
                           route=route,
                           dist_km=dist_km,
                           naive_dist=round(naive_dist,3),
                           fuel_saved=round(fuel_saved_l,3),
                           co2_saved=co2_saved,
                           full_bins_count=full_bins.shape[0])

if __name__ == "__main__":
    app.run(debug=True)
