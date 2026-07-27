from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from data import create_sequences, load_data, prepare_data, create_dataloaders

from model import LSTMAttentionModel

from train import train_model, predict

from evaluate import inverse_transform_target, evaluate_predictions

from visualization import plot_training_history, plot_predictions, plot_attention_weights

def main():
    WINDOW_SIZE = 24                # 24 hours of historical data to predict the next hour's pm2.5 value
    BATCH_SIZE = 64

    HIDDEN_SIZE = 64
    NUM_LAYERS = 1
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 1
    PATIENCE = 5

    # Load and preprocess the data, returning the scaled training, validation, and test sets along with the scaler and feature columns
    df = load_data()
    (x_train, y_train, x_val, y_val, x_test, y_test, scaler) = prepare_data(df, WINDOW_SIZE)

    print("Training input shape:", x_train.shape)
    print("Training target shape:", y_train.shape)

    print("Validation input shape:", x_val.shape)
    print("Validation target shape:", y_val.shape)

    print("Test input shape:", x_test.shape)
    print("Test target shape:", y_test.shape)

    # Create PyTorch data loaders for training, validation, and testing datasets
    train_loader, val_loader, test_loader = create_dataloaders(x_train,y_train, x_val, y_val, x_test, y_test, BATCH_SIZE)

    number_of_features = x_train.shape[2]

    model = LSTMAttentionModel(input_size=number_of_features, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS)

    criterion = nn.MSELoss()

    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)

    train_losses, val_losses = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_function=criterion,
        optimizer=optimizer,
        epochs=NUM_EPOCHS,
        patience=PATIENCE
    )

    test_predictions, test_targets, attention_weights = predict(model, test_loader)

    
    predictions_original = inverse_transform_target(test_predictions, scaler, number_of_features)

    targets_original = inverse_transform_target(test_targets, scaler, number_of_features)

    metrics = evaluate_predictions(targets_original, predictions_original)

    print("\nTest Evaluation Metrics")
    print("-----------------------")
    print(f"MAE:  {metrics['MAE']:.4f}")
    print(f"RMSE: {metrics['RMSE']:.4f}")
    print(f"R²:   {metrics['R2']:.4f}")

    plot_training_history(train_losses, val_losses)

    plot_predictions(targets_original, predictions_original)

    plot_attention_weights(attention_weights, sample_index=0)


if __name__ == "__main__":
    main()