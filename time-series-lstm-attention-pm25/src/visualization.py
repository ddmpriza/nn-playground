import matplotlib.pyplot as plt
import numpy as np

def plot_training_history(train_losses, val_losses):
    epochs = range(1, len(train_losses) + 1)            # Create a range of epoch numbers based on the length of the training losses

    plt.figure(figsize=(10, 5))                         # Create a new figure with a specified size for better visibility of the plot

    plt.plot(epochs, train_losses, label="Training Loss")

    plt.plot(epochs, val_losses, label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# actual_values: Ground-truth values
# predicted_values: Model predictions
# number_of_points: Maximum number of values to display
# Plot actual and predicted target values
def plot_predictions(actual_values, predicted_values, number_of_points=200):
    points_to_plot = min(number_of_points, len(actual_values), len(predicted_values))          # Determine the number of points to plot based on the minimum of the specified number, actual values length, and predicted values length

    plt.figure(figsize=(12, 5))

    plt.plot(actual_values[:points_to_plot], label="Actual Values")

    plt.plot(predicted_values[:points_to_plot], label="Predicted Values")

    plt.xlabel("Time Step")
    plt.ylabel("PM2.5")
    plt.title("Actual vs Predicted PM2.5 Values")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# Plot attention weights for one prediction sample
def plot_attention_weights(attention_weights, sample_index=0):
    # If attention_weights is a PyTorch tensor, convert it to a NumPy array, so that it can be easily plotted using matplotlib
    if not isinstance(attention_weights, np.ndarray):
        attention_weights = (attention_weights.detach().cpu().numpy())

    weights = attention_weights[sample_index]                   # Extract the attention weights for the specified sample index from the attention weights array

    plt.figure(figsize=(10, 4))

    plt.plot(weights, marker="o")

    plt.xlabel("Time Step")
    plt.ylabel("Attention Weight")
    plt.title(f"Attention Weights (Sample {sample_index})")

    plt.grid(True)
    plt.tight_layout()
    plt.show()