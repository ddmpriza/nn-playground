import copy
import torch

def train_one_epoch(model, data_loader, loss_function, optimizer):
    model.train()           # Set the model to training mode
    total_loss = 0.0        # Iterate over batches of data from the data loader

    # features: input sequences     (batch_size, sequence_length, input_size)
    # targets: actual pm2.5 values for the next timestep  (batch_size, 1)
    for features, targets in data_loader:
        optimizer.zero_grad()                               # Clear the gradients of all optimized parameters to prevent accumulation from previous iterations

        predictions, attention_weights = model(features)     # Forward pass: Compute predicted pm2.5
        loss = loss_function(predictions, targets)           # Compute the loss between predicted and actual pm2.5 values
        loss.backward()                                      # Backward pass: Compute gradients of the loss with respect to model
        optimizer.step()                                     # Update model parameters based on computed gradients
        total_loss += loss.item()                            # Accumulate the loss for this batch

    average_loss = total_loss / len(data_loader)             # Compute the average loss over all batches
    return average_loss


def train_model(model, train_loader, val_loader, loss_function, optimizer, epochs, patience):
    train_losses = []                   # List to store training losses for each epoch
    val_losses = []                     # List to store validation losses for each epoch
    best_val_loss = float("inf")        # Initialize the best validation loss to infinity to ensure any actual loss will be lower

    best_model_weights = copy.deepcopy( model.state_dict())  # Store the initial model weights to revert back to the best model later)

    epochs_without_improvement = 0

    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, loss_function, optimizer)  # Train the model for one epoch
        val_loss = evaluate(model, val_loader, loss_function)                        # Evaluate the model on the validation set
        train_losses.append(train_loss)                                              # Store the training loss for this epoch
        val_losses.append(val_loss)                                                  # Store the validation loss for this epoch

        print(f"Epoch {epoch + 1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:                                                # Check if the current validation loss is better than the best recorded
            best_val_loss = val_loss                                                # Update the best validation loss
            best_model_weights = copy.deepcopy(model.state_dict())                  # Save the current model weights as the best model
            epochs_without_improvement = 0                                          # Reset the counter for epochs without improvement
        else:
            epochs_without_improvement += 1                                         # Increment the counter for epochs without improvement

        if epochs_without_improvement >= patience:                                  # Check if early stopping condition is met
            print("Early stopping triggered.")
            break

    return train_losses, val_losses
       

def evaluate(model, data_loader, loss_function):
    # Set the model to evaluation mode - disables dropout and batch normalization layers, if any, to ensure consistent behavior during evaluation
    model.eval()

    # Initialize a variable to accumulate the total loss across all batches
    total_loss = 0.0

    # Disable gradient calculations during evaluation
    with torch.no_grad():

        # Process one batch at a time
        for features, targets in data_loader:
            predictions, attention_weights = model(features)                # Forward pass

            loss = loss_function(predictions, targets)      # Compute the loss

            total_loss += loss.item()                       # Accumulate evaluation loss

    average_loss = total_loss / len(data_loader)            # Compute the average loss over all batches
    return average_loss


def predict(model, data_loader):
    model.eval()

    all_predictions = []
    all_attention_weights = []
    all_targets = []

    # Disable gradient calculations during prediction to save memory and computation
    with torch.no_grad():                                               
        for features, targets in data_loader:                           # Iterate over batches of data from the data loader
            predictions, attention_weights = model(features)            # Forward pass: Compute predicted pm2.5 values and attention weights    

            all_predictions.append(predictions)
            all_attention_weights.append(attention_weights)
            all_targets.append(targets)
    predictions = torch.cat(all_predictions, dim=0)                     # Concatenate all batch predictions into a single tensor
    attention_weights = torch.cat( all_attention_weights, dim=0 )       # Concatenate all batch attention weights into a single tensor
    targets = torch.cat(all_targets, dim=0)                             # Concatenate all batch targets into a single tensor

    return predictions, targets, attention_weights