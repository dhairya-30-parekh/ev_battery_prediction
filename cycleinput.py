import pandas as pd

# Load dataset
df = pd.read_csv("battery_dataset.csv")

# 1. Nominal capacity (first cycle BCt)
C_nominal = df["Battery Capacity (BCt)"].iloc[0]

# 2. C-rates
df["Charge_C_rate"] = df["Charging Current"] / C_nominal
df["Discharge_C_rate"] = df["Discharging Current"] / C_nominal

# 3. Voltage & Temperature differences
df["Delta_V"] = df["Charging Voltage"] - df["Discharging Voltage"]
df["Delta_T"] = df["Charging  Temperature"] - df["Discharging Temperature"]

# 4. Relative capacity fade
df["Relative_Capacity"] = df["Battery Capacity (BCt)"] / C_nominal

# 5. Rolling average of capacity (trend)
df["Capacity_rolling_mean"] = df["Battery Capacity (BCt)"].rolling(window=5, min_periods=1).mean()

# 6. SOH drop rate
df["Delta_SOH"] = df["State of Health (SOH)"].diff().fillna(0)

# 7. Approx energy throughput
df["Charge_Energy"] = df["Charging Current"] * df["Charging Voltage"]
df["Discharge_Energy"] = df["Discharging Current"] * df["Discharging Voltage"]
df["kms driven"]=df["cycle"]*200
df["vehicle_age"]=df["cycle"]/365
df['avg_temp'] = (df['Charging  Temperature'] + df['Discharging Temperature']) / 2
# Preview engineered features
print(df.head(10))
print(df.columns)
# Save new dataset
df=df.to_csv("battery_dataset_engineered.csv", index=False)