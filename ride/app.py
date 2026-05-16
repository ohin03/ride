from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import datetime
import uvicorn

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# মডেল লোড
model = joblib.load('models/fare_model.pkl')
time_model = joblib.load('models/time_model.pkl')
model_columns = joblib.load('models/model_columns.pkl')

FUEL_DATA = {
    'bike': {'efficiency': 35.0, 'price_per_liter': 180.0, 'fuel_name': 'Octane'},
    'car': {'efficiency': 12.0, 'price_per_liter': 180.0, 'fuel_name': 'Octane'},
    'cng': {'efficiency': 18.0, 'price_per_unit': 80.0, 'fuel_name': 'CNG'},
    'bus': {'efficiency': 4.0, 'price_per_liter': 160.0, 'fuel_name': 'Diesel'}
}

class RideRequest(BaseModel):
    distance: float
    vehicle: str

@app.post("/predict")
async def predict_fare(data: RideRequest):
    now = datetime.datetime.now()
    
    # ইনপুট তৈরি
    input_dict = {
        'ride_distance': [data.distance],
        'hour': [now.hour],
        'day_of_week': [now.weekday()]
    }
    
    # One-hot encoding mapping
    for col in model_columns:
        if col.startswith('vehicle_type_'):
            input_dict[col] = [1 if f"vehicle_type_{data.vehicle}" == col else 0]
            
    input_df = pd.DataFrame(input_dict)[model_columns]
    fare_prediction = model.predict(input_df)[0]
    time_prediction = time_model.predict(input_df)[0]

    fuel_cost = None
    fuel_label = None
    if data.vehicle in FUEL_DATA:
        info = FUEL_DATA[data.vehicle]
        if 'price_per_liter' in info:
            units_needed = data.distance / info['efficiency']
            fuel_cost = round(units_needed * info['price_per_liter'], 2)
        elif 'price_per_unit' in info:
            units_needed = data.distance / info['efficiency']
            fuel_cost = round(units_needed * info['price_per_unit'], 2)
        fuel_label = f"{info['fuel_name']} fuel cost"
    
    return {
        "fare": round(float(fare_prediction), 2),
        "time": round(float(time_prediction), 2),
        "time_minutes": int(time_prediction),
        "type": f"ML Predicted {data.vehicle.upper()}",
        "fuel_cost": fuel_cost,
        "fuel_label": fuel_label
    }

@app.post("/predict_time")
async def predict_travel_time(data: RideRequest):
    """Predict travel time for a specific vehicle and distance"""
    now = datetime.datetime.now()
    
    input_dict = {
        'ride_distance': [data.distance],
        'hour': [now.hour],
        'day_of_week': [now.weekday()]
    }
    
    # One-hot encoding for vehicle type
    for col in model_columns:
        if col.startswith('vehicle_type_'):
            input_dict[col] = [1 if f"vehicle_type_{data.vehicle}" == col else 0]
    
    input_df = pd.DataFrame(input_dict)[model_columns]
    time_minutes = time_model.predict(input_df)[0]
    
    # Convert to readable format
    hours = int(time_minutes // 60)
    minutes = int(time_minutes % 60)
    
    return {
        "vehicle": data.vehicle.upper(),
        "distance": data.distance,
        "travel_time_minutes": round(time_minutes, 2),
        "formatted_time": f"{hours}h {minutes}m" if hours > 0 else f"{minutes} min",
        "prediction_time": datetime.datetime.now().isoformat()
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)