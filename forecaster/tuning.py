from datetime import datetime
from forecaster.forecast_torch import Forecaster, load_config
from microgrid.demand import DemandData
from microgrid.PV import PVData
import os
import yaml

config = load_config()
data = DemandData()

# data = PVData()
# Create parent directory with timestamp
timestamp = datetime.now().strftime("%d-%m-%Y_%H-%M")
parent_dir = f"models/model_{timestamp}/"
os.makedirs(parent_dir, exist_ok=True)

layer_options = [2, 3]
units_options = [64, 128]

for num_layers in layer_options:
    for num_units in units_options:
        subfolder_name = f"units{num_units}_layers{num_layers}"
        model_dir = os.path.join(parent_dir, subfolder_name)
        os.makedirs(model_dir, exist_ok=True)

        # Initialize model
        forecaster = Forecaster(model_dir=model_dir)
        forecaster.config = config.copy()
        forecaster.data_opt = forecaster.config['data_opt']
        forecaster.model_opt = forecaster.config['model_opt']

        # Update hyperparameters
        forecaster.config["LSTM_layers"] = num_layers
        forecaster.config["LSTM_num_hidden_units"] = num_units

        # Also update model options for consistency
        forecaster.model_opt["LSTM_layers"] = num_layers
        forecaster.model_opt["LSTM_num_hidden_units"] = num_units

        # Prepare and train
        forecaster.set_data_opt()
        forecaster.prepare_data(data.data)
        forecaster.fit()

        # Save updated config (with layers & units)
        config_path = os.path.join(model_dir, "config_used.yaml")
        with open(config_path, 'w') as f:
            yaml.dump(forecaster.config, f, sort_keys=False)
