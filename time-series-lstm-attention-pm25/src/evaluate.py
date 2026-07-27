import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Inverse transform the scaled target values to their original scale
def inverse_transform_target(scaled_values, scaler, number_of_features, target_column_index=0):
    scaled_values = np.asarray(scaled_values).reshape(-1)                   # Reshape the scaled values to a 1D array

    placeholder_data = np.zeros((len(scaled_values), number_of_features))   # Create a placeholder array with zeros for all features
    placeholder_data[:, target_column_index] = scaled_values                # Replace the target column with the scaled values

    original_scale_values = scaler.inverse_transform(placeholder_data)      # Inverse transform the placeholder data to get the original scale values

    return original_scale_values[:, target_column_index]                    # Return the target column in its original scale


# Calculate metrics (MAE, RMSE, R2) for the model's predictions
def evaluate_predictions(actual_values, predicted_values):
    mae = mean_absolute_error(actual_values, predicted_values)              # Mean Absolute Error: measures the average magnitude of the errors in a set of predictions, without considering their direction

    rmse = mean_squared_error(actual_values, predicted_values) ** 0.5       # Root Mean Squared Error: measures the square root of the average of squared differences between prediction and actual observation, giving higher weight to larger errors

    r2 = r2_score(actual_values, predicted_values)                          # R-squared: statistical measure of how close the data are to the fitted regression line, indicating the proportion of variance explained by the model    

    return {"MAE": mae, "RMSE": rmse, "R2": r2}