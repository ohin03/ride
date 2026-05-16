import pandas as pd
import numpy as np
import random

def generate_bd_data(samples=5000):
    data = []
    # বাংলাদেশের বাস্তব স্পিড (মে २०२६)
    vehicles = {
        'bike': {'base': 30, 'per_km': 15, 'avg_speed': 50},  # km/h - বাইক দ্রুত
        'cng': {'base': 50, 'per_km': 12, 'avg_speed': 40},   # km/h - সিএনজি ধীর
        'car': {'base': 100, 'per_km': 30, 'avg_speed': 45},  # km/h
        'bus': {'base': 10, 'per_km': 2.5, 'avg_speed': 45}   # km/h - বাস বাইকের চেয়ে বেশি
    }
    
    for _ in range(samples):
        v_type = random.choice(['bike', 'cng', 'car', 'bus'])
        dist = round(random.uniform(0.5, 50.0), 2)
        hour = random.randint(0, 23)
        day = random.randint(0, 6)
        
        # ট্রাফিক ও ডিমান্ড মাল্টিপ্লায়ার (সকাল ও বিকেলে ভাড়া একটু বেশি)
        multiplier = 1.3 if hour in [8,9,10,17,18,19,20] else 1.0
        
        v = vehicles[v_type]
        fare = (v['base'] + (dist * v['per_km'])) * multiplier
        fare += random.uniform(-5, 5) # র্যান্ডম নয়েজ
        
        # ভ্রমণ সময় গণনা (ট্রাফিকের উপর ভিত্তি করে)
        traffic_factor = 1.5 if hour in [8,9,10,17,18,19,20] else 1.0
        travel_time = round((dist / v['avg_speed']) * 60 * traffic_factor, 2)  # মিনিটে
        
        data.append([dist, hour, day, v_type, round(fare, 2), travel_time])
        
    return pd.DataFrame(data, columns=['ride_distance', 'hour', 'day_of_week', 'vehicle_type', 'fare_amount', 'travel_time'])

df = generate_bd_data(5000)
df.to_csv('data/bangladesh_rides.csv', index=False)
print("✅ 5000+ Lines of BD Ride Data Created!")