# PM2.5 Forecasting with LSTM & Attention Mechanism

Time series prediction of Beijing air pollution using LSTM networks with custom self-attention mechanism for interpretable temporal modeling.

## Dataset

- **Source**: Beijing PM2.5 Data (2010-2014)
- **Features**: 
  - Original: PM2.5, TEMP, DEWP, PRES, Iws
  - Engineered: dew_point_diff, pm2.5_previous_day, pm2.5_daily_mean
- **Samples**: 41,757 hourly measurements

## Model Architecture

### Feature Engineering
- **Dew Point Difference**: TEMP - DEWP (atmospheric stability indicator)
- **Temporal Features**: 24-hour lag and rolling mean
- **Feature Selection**: Correlation-based selection (PM2.5, DEWP, temporal features)

### Neural Network Design
- **Input**: 128 timesteps × 4 features sliding window
- **Base Model**: LSTM with 64 units (return_sequences=True)
- **Attention**: Custom self-attention layer
- **Output**: Dense(1) for PM2.5 prediction

## Training Configuration

- **Train/Val/Test Split**: 70%/15%/15% (temporal split)
- **Window Size**: 128 hours (≈5.3 days)
- **Batch Size**: 128
- **Optimizer**: Adam
- **Loss**: MSE
- **Early Stopping**: Patience=10 epochs
- **Training Time**: ~100 epochs

## Attention Mechanism

The custom `SelfAttention` layer:
- Learns feature importance weights during training
- Provides interpretable attention scores per timestep
- Allows visualization of what temporal patterns the model focuses on

## Performance

- **Test Loss (MSE)**: [Value from your training]
- **MAE for PM2.5**: [Value from your training]
- **Attention Analysis**: Clear focus on recent timesteps and periodic patterns