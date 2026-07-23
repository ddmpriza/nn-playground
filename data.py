import kagglehub
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Load the dataset from Kaggle
def load_data():
    path = kagglehub.dataset_download("djhavera/beijing-pm25-data-data-set")
    csv_path = path + "/PRSA_data_2010.1.1-2014.12.31.csv"
    df = pd.read_csv(csv_path)

    return df

# Extract new relevant features
def engineer_features(df):
    df = df.copy()
    df["dew_point_diff"] = df["TEMP"] - df["DEWP"]
    # Create a new feature for the previous day's pm2.5 value by shifting the pm2.5 column by 24 hours (hourly data)
    df["pm2.5_previous_day"] = df["pm2.5"].shift(24)
    df["pm2.5_daily_mean"] = (
        df["pm2.5"]
        .shift(1)
        # Calculate the rolling mean of pm2.5 over a window of 24 hours to get the daily mean
        .rolling(window=24)
        .mean()
    )
    
    return df

# Select relevant features and clean the dataset (duplicates, NaN values)
def select_features(df):
    features = [
        "pm2.5",
        "DEWP",
        "pm2.5_previous_day",
        "pm2.5_daily_mean",
    ]

    df = df[features]
    df = df.dropna()
    df = df.reset_index(drop=True)

    return df

# Create sequences of data for time series prediction
def create_sequences(data, window_size):
    x = []
    y = []

    for i in range(len(data) - window_size):
        # Create a sequence of window_size values for the input features
        x.append(data[i:i + window_size])
        # Predict the next value of pm2.5 based on the previous window_size values
        y.append(data[i + window_size, 0])

    x = np.array(x)
    y = np.array(y)

    return x, y

# Split the dataset into training, validation, and test sets
def split_data(df):
    train_end = int(len(df) * 0.70)
    val_end = int(len(df) * 0.85)

    # iloc is used to select rows by integer location
    # useful for splitting the dataset into train, validation, and test sets based on calculated indices
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df

# Scale the data using MinMaxScaler
def scale_data(train_df, val_df, test_df):
    # Transform the data using MinMaxScaler to scale the features to a range between 0 and 1
    scaler = MinMaxScaler()

    train_scaled = scaler.fit_transform(train_df)
    val_scaled = scaler.transform(val_df)
    test_scaled = scaler.transform(test_df)

    return train_scaled, val_scaled, test_scaled, scaler

# Prepare the data for training, validation, and testing
def prepare_data(df, window_size):
    # Call functions enginner feautre for new features creation
    df = engineer_features(df)
    # Call function select_features to select relevant features and clean the dataset
    df = select_features(df)

    # Split the dataset into training, validation, and test sets
    train_df, val_df, test_df = split_data(df)

    # Scale the data using MinMaxScaler
    train_scaled, val_scaled, test_scaled, scaler = scale_data(
        train_df,
        val_df,
        test_df
    )

    # Create sequences of data for time series prediction
    x_train, y_train = create_sequences(train_scaled, window_size)
    x_val, y_val = create_sequences(val_scaled, window_size)
    x_test, y_test = create_sequences(test_scaled, window_size)

    return (
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
        scaler
    )