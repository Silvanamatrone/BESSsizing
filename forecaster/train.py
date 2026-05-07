from datetime import datetime
from forecaster.forecast_torch import Forecaster
import shutil
from microgrid.PV import PVData
from microgrid.demand import DemandData

# Initialize
data = DemandData()


timestamp = datetime.now().strftime("%d-%m-%Y_%H-%M")
model_dir = f"models/model_{timestamp}/"

forecaster = Forecaster(model_dir=model_dir)

forecaster.load_config()
forecaster.set_data_opt()

forecaster.prepare_data(data.data)
forecaster.fit()
shutil.copy("config.yaml", model_dir + "/config_used.yaml")
