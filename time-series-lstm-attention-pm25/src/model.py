import torch
import torch.nn as nn

# Define the LSTM with attention mechanism
# nn.Module: Base class for all neural network modules
class LSTMAttentionModel(nn.Module):
    # Initialize layers and parameters
    # input_size: Number of expected features in the input
    # hidden_size: Number of features in the hidden state
    # num_layers: Number of LSTM layers
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,       # input_size: Number of features at each timestep (PM2.5, DEWP, PM2.5 previous day, PM2.5 daily mean)
            hidden_size=hidden_size,     # hidden_size: Size of the LSTM hidden representation (Size of internal memory of the LSTM)
            num_layers=num_layers,       # num_layers: Number of LSTM layers
            batch_first=True             # batch_first: If True, then the input and output tensors are provided as (batch, seq, feature)
        )

        self.attention = nn.Linear(hidden_size, 1)      # Linear layer to convert each timestep's hidden representation to attention score
        self.output_layer = nn.Linear(hidden_size, 1)  # Linear layer to convert the final hidden representation to the output

        # Define the forward pass of the model
        # x: Input tensor of shape (batch_size, sequence_length, input_size)
    def forward(self, x):
        # Shape: (batch_size, sequence_length, hidden_size)
        # hidden_state: Current description of the content so far
        # cell_state: Long term memory of the LSTM
        lstm_output, (hidden_state, cell_state) = self.lstm(x)          # Keeps track of the long-term dependencies in the sequence

        # Shape: (batch_size, sequence_length, 1)
        attention_scores = self.attention(lstm_output)                  # Compute attention scores for each timestep in the sequence

        # dim=1: sequence_length dimension (batch_size, sequence_length, hidden_size), so that the softmax is applied across the sequence length for each batch
        attention_weights = torch.softmax(attention_scores, dim=1)      # Transform attention scores to weights that sum to 1 across the sequence


        # Shape: (batch_size, sequence_length, hidden_size)
        weighted_output = lstm_output * attention_weights               # Apply attention weights to the LSTM output to focus on important timesteps

        # Shape: (batch_size, hidden_size)
        context_vector = torch.sum(weighted_output, dim=1)              # Aggregate the weighted sum across the sequence to form a context vector that summarizes the important information

        # Shape: (batch_size, 1)
        prediction = self.output_layer(context_vector)                  # Pass the context vector through the output layer to produce the final prediction

        return prediction, attention_weights