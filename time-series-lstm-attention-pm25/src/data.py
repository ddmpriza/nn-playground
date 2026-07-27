import kagglehub
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import torch 
from torch.utils.data import TensorDataset, DataLoader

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
    features = ["pm2.5", "DEWP", "pm2.5_previous_day", "pm2.5_daily_mean"]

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

    return x, y             # numpy arrays with shapes (number_of_samples, window_size, number_of_features) and (number_of_samples,) 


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
    train_scaled, val_scaled, test_scaled, scaler = scale_data(train_df, val_df, test_df)

    # Create sequences of data for time series prediction
    x_train, y_train = create_sequences(train_scaled, window_size)
    x_val, y_val = create_sequences(val_scaled, window_size)
    x_test, y_test = create_sequences(test_scaled, window_size)

    # x_(train, val, test): Input sequences with shape (number_of_samples, window_size, number_of_features)  e.g. (1000, 24, 4) for 1000 samples, 24 hours of historical data, and 4 features
    # y_(train, val, test): Target values (pm2.5) for the next timestep with shape (number_of_samples,) e.g. (1000,) for 1000 samples
    return (x_train, y_train, x_val, y_val, x_test, y_test, scaler)


# Create PyTorch data loaders from the prepared data
# x_(train, val, test): Input sequences with shape (number_of_samples, window_size, number_of_features)  e.g. (1000, 24, 4) for 1000 samples, 24 hours of historical data, and 4 features
# y_(train, val, test): Target values (pm2.5) for the next timestep with shape (number_of_samples,) e.g. (1000,) for 1000 samples
# batch_size: Number of samples per batch for training, validation, and testing
def create_dataloaders(x_train, y_train, x_val, y_val, x_test, y_test, batch_size):
    # Convert the numpy arrays to PyTorch tensors with dtype=torch.float32 for compatibility with PyTorch models
    x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)

    x_val_tensor = torch.tensor(x_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32)

    x_test_tensor = torch.tensor(x_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

    # Create PyTorch TensorDataset objects for training, validation, and testing datasets
    # TensorDataset combines the input features and target values into a single dataset object that can be easily used with DataLoader for batching and shuffling
    train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(x_val_tensor, y_val_tensor)
    test_dataset = TensorDataset(x_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader