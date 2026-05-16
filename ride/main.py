import pandas as pd
from src.engineering import preprocess_data
from src.trainer import train_and_save, train_time_model

# ১. ডেটা লোড
df = pd.read_csv('data/bangladesh_rides.csv')

# ২. ডেটা প্রসেস
df_prepared = preprocess_data(df)

# ३. ফিচার ও টার্গেট আলাদা করা
X = df_prepared.drop(['fare_amount', 'travel_time'], axis=1)
y_fare = df_prepared['fare_amount']
y_time = df_prepared['travel_time']

# ४. ট্রেইনিং শুরু
print("⏳ Training fare model...")
train_and_save(X, y_fare)
print("✅ Fare model saved in models/fare_model.pkl")

print("⏳ Training time prediction model...")
train_time_model(X, y_time)
print("✅ Time model saved in models/time_model.pkl")

print("\n✅ All models trained successfully!")