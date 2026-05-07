import os
import torch
import torch.nn as nn
from joblib import dump, load
from forecaster.data_util import prepare_data_train
import yaml
import pandas as pd
from torch.utils.data import random_split, DataLoader, TensorDataset

def load_config(config_path="config.yaml"):
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


class LSTMForecast(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, n_timesteps, num_layers=1, dropout=0.3):
        super().__init__()
        self.n_timesteps = n_timesteps

        # Encoder: processes input sequence
        self.encoder = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Linear projection for decoder input
        self.decoder_input = nn.Linear(hidden_dim, hidden_dim)

        # Decoder: generates output sequence
        self.decoder = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # Output layer
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x: (batch, input_seq_len, input_dim)
        enc_out, (h, c) = self.encoder(x)

        # Use the last hidden state as summary context
        context = h[-1]  # (batch, hidden_dim)

        # Repeat context for each forecast timestep
        context = self.decoder_input(context)
        context = context.unsqueeze(1).repeat(1, self.n_timesteps, 1)

        # Decode
        dec_out, _ = self.decoder(context, (h, c))
        dec_out = self.dropout(dec_out)

        # Final projection to target dimension
        return self.out(dec_out)  # (batch, n_timesteps, output_dim)


def train_model(model, train_X, train_y, model_opt):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(model_opt['lr']))
    criterion = nn.MSELoss()

    dataset = TensorDataset(
        torch.tensor(train_X, dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.float32)
    )
    dataloader = DataLoader(dataset, batch_size=model_opt['batch_size'], shuffle=True)

    for epoch in range(model_opt['epochs']):
        epoch_loss = 0.0
        for X_batch, y_batch in dataloader:
            optimizer.zero_grad()
            output = model(X_batch)

            if output.shape != y_batch.shape:
                y_batch = y_batch.view_as(output)

            loss = criterion(output, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * X_batch.size(0)

        epoch_loss /= len(dataset)
        print(f"Epoch {epoch + 1}/{model_opt['epochs']} - Loss: {epoch_loss:.6f}")

    return model


class Forecaster:
    def __init__(self, model_dir='models/default/', config_path='config.yaml'):
        self.model_opt = None
        self.data_opt = None
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        self.model = None
        self.scaler_X = None
        self.scaler_y = None
        self.train_X = None
        self.train_y = None
        self.config = config_path

    def load_config(self):
        with open(self.config, 'r') as file:
            config = yaml.safe_load(file)
            self.data_opt = config["data_opt"]
            self.model_opt = config["model_opt"]

    def set_data_opt(self):
        # Columns used for training: features + output
        self.data_opt['columns'] = self.data_opt['features'] + self.data_opt['out_col']
        self.data_opt['n_features'] = len(self.data_opt['features']) + 1
        self.data_opt['target_col'] = self.data_opt['out_col'][0]  # support first target only

    def prepare_data(self, df):
        df = df.copy()

        # Get target column from config
        target_col = self.data_opt['out_col'][0]  # support single target for now
        self.data_opt['target_col'] = target_col

        # Convert datetime column
        time_col = self.data_opt.get('time_col', 'Time')
        df[time_col] = pd.to_datetime(df[time_col])

        # Remove duplicate timestamps before setting index
        df = df.drop_duplicates(subset=time_col)

        # Set datetime column as index
        df.set_index(time_col, inplace=True)

        # Create default time features if they exist in features
        if 'month' in self.data_opt['features']:
            df['month'] = df.index.month
        if 'day' in self.data_opt['features']:
            df['day'] = df.index.dayofweek
        if 'hour' in self.data_opt['features']:
            df['hour'] = df.index.hour
        if 'minute' in self.data_opt['features']:
            df['minute'] = df.index.minute

        # Optional lag-based features if target column exists
        if target_col in df.columns:
            if 'weekly_lag' in self.data_opt.get('features', []):
                df['weekly_lag'] = df[target_col].shift(672)
            if 'previous_peak' in self.data_opt.get('features', []):
                df['date'] = df.index.date
                df['previous_peak'] = df.groupby('date')[target_col].transform('max').shift(96)

        # Drop rows with NaNs in selected features + target
        # df.dropna(subset=self.data_opt['features'] + [target_col], inplace=True)

        # Train/test split
        split_index = int(len(df) * self.data_opt['tr_per'])
        train = df.iloc[:split_index]

        # Prepare X, y using your helper
        X, y, scaler_X, scaler_y = prepare_data_train(train, self.data_opt)
        y = y.reshape((y.shape[0], y.shape[1], 1))

        self.train_X = X
        self.train_y = y
        self.scaler_X = scaler_X
        self.scaler_y = scaler_y

        dump(scaler_X, open(os.path.join(self.model_dir, "scaler_X.pkl"), 'wb'))
        dump(scaler_y, open(os.path.join(self.model_dir, "scaler_y.pkl"), 'wb'))

    def fit(self):
        print("Training LSTMForecast model...")

        # --- inizializzazione modello ---
        self.model = LSTMForecast(
            input_dim=self.data_opt['n_features'],
            hidden_dim=self.model_opt['LSTM_num_hidden_units'],
            output_dim=len(self.data_opt['out_col']),
            n_timesteps=self.data_opt['n_timesteps'],
            num_layers=self.model_opt['LSTM_layers'],
            dropout=self.model_opt.get('dropout', 0.3)
        )

        optimizer = torch.optim.Adam(self.model.parameters(), lr=float(self.model_opt['lr']))
        criterion = nn.MSELoss()

        dataset = TensorDataset(
            torch.tensor(self.train_X, dtype=torch.float32),
            torch.tensor(self.train_y, dtype=torch.float32)
        )

        val_split = self.model_opt.get('validation_split', 0.2)
        val_size = int(len(dataset) * val_split)
        train_size = len(dataset) - val_size

        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
        train_loader = DataLoader(train_dataset, batch_size=self.model_opt['batch_size'], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.model_opt['batch_size'], shuffle=False)

        # --- training loop ---
        for epoch in range(self.model_opt['epochs']):
            self.model.train()
            train_loss = 0.0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                output = self.model(X_batch)
                if output.shape != y_batch.shape:
                    y_batch = y_batch.view_as(output)
                loss = criterion(output, y_batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * X_batch.size(0)
            train_loss /= len(train_dataset)

            # --- validation ---
            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    output = self.model(X_batch)
                    if output.shape != y_batch.shape:
                        y_batch = y_batch.view_as(output)
                    loss = criterion(output, y_batch)
                    val_loss += loss.item() * X_batch.size(0)
            val_loss /= len(val_dataset)

            print(f"Epoch {epoch + 1}/{self.model_opt['epochs']} "
                  f"- Train Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f}")

        # --- fine training: salva modello e config ---
        model_path = os.path.join(self.model_dir, "model.pt")
        torch.save(self.model.state_dict(), model_path)
        print(f"Modello salvato in: {model_path}")

        # salva anche la config effettivamente usata
        config_used = {
            "data_opt": self.data_opt,
            "model_opt": self.model_opt
        }
        config_save_path = os.path.join(self.model_dir, "config_used.yaml")
        with open(config_save_path, "w") as f:
            yaml.safe_dump(config_used, f)

        print(f"Configurazione salvata in: {config_save_path}")

    def load_model(self):
        print("Loading saved model...")
        self.model = LSTMForecast(
            input_dim=self.data_opt['n_features'],
            hidden_dim=self.model_opt['LSTM_num_hidden_units'],
            output_dim=len(self.data_opt['out_col']),
            n_timesteps=self.data_opt['n_timesteps'],
            num_layers=self.model_opt['LSTM_layers']
        )
        self.model.load_state_dict(torch.load(os.path.join(self.model_dir, "model.pt")))
        self.model.eval()

        self.scaler_X = load(open(os.path.join(self.model_dir, "scaler_X.pkl"), 'rb'))
        self.scaler_y = load(open(os.path.join(self.model_dir, "scaler_y.pkl"), 'rb'))

    def _prepare_input_for_prediction(self, df_input):
        df = df_input.copy()
        target_col = self.data_opt['target_col']

        # --- TEST SPLIT: keep only rows after training period ---
        split_index = int(len(df) * self.data_opt['tr_per'])

        # Include last n_back rows of training for context
        start_idx = max(0, split_index - self.data_opt['n_back'])
        df = df.iloc[start_idx:]

        # Add numeric time features
        if 'month' in self.data_opt['features']:
            df['month'] = df.index.month
        if 'day' in self.data_opt['features']:
            df['day'] = df.index.dayofweek
        if 'hour' in self.data_opt['features']:
            df['hour'] = df.index.hour
        if 'minute' in self.data_opt['features']:
            df['minute'] = df.index.minute

        # Drop rows with NaNs in features + target
        df.dropna(subset=self.data_opt['features'] + [target_col], inplace=True)

        input_features = self.data_opt['features'] + [target_col]
        return df[input_features]

    def predict(self, df_input, inverse_transform=True):
        df_ready = self._prepare_input_for_prediction(df_input)

        X = df_ready.values.reshape(
            1, self.data_opt['n_back'], self.data_opt['n_features']
        )
        X_scaled = self.scaler_X.transform(X.reshape(1, -1)).reshape(
            1, self.data_opt['n_back'], self.data_opt['n_features']
        )
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            y_pred = self.model(X_tensor).numpy()

        if inverse_transform:
            y_pred = self.scaler_y.inverse_transform(y_pred.reshape(-1, y_pred.shape[1]))
            y_pred = y_pred.reshape(1, y_pred.shape[1], 1)

        return y_pred.ravel()
