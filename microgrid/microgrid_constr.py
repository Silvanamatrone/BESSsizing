import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from microgrid.grid_parameters import bounds as bounds
from microgrid.grid_parameters import parameters as param
import matplotlib.pyplot as plt
from microgrid.PV import PVData
from microgrid.demand import DemandData
from forecaster.forecast_torch import Forecaster

# Define bounds for various constraints
bounds = {
    'soc': {'min': 0.1, 'max': 1.0},
    'applied_current': {'min': -10, 'max': 10},  # Example values, adjust as needed
    'voltage': {'min': 300, 'max': 400},
    'battery_power': {'min': -5000, 'max': 5000},  # in kW
    'network_power': {'min': -5000, 'max': 5000}  # in kW
}

# Parameters for the battery
param = {
    'resistance': 0.01,  # Example internal resistance
    'v_0': 350,  # Base voltage
    'capacity': 50  # Battery capacity in kWh
}


class MicroGridConstr(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None, pv_forecaster_dir=None, pv_forecaster_config=None, load_forecaster_dir=None,
                 load_forecaster_config=None, episode_length=None,
                 horizon=96, start_date='2024-01-11', end_date='2025-05-31'):
        self.battery = SimpleBattery()
        self.pv_plant = GridComponent(PVData(), Forecaster(pv_forecaster_dir, pv_forecaster_config))
        self.load = GridComponent(DemandData(), Forecaster(load_forecaster_dir, load_forecaster_config))
        self.pv_plant.forecaster.load_config()
        self.pv_plant.forecaster.set_data_opt()
        self.pv_plant.forecaster.load_model()

        self.max_pv = self.pv_plant.data.max_value()
        self.min_pv = self.pv_plant.data.min_value()
        self.max_load = self.load.data.max_value()
        self.min_load = self.load.data.min_value()

        self.load.forecaster.load_config()
        self.load.forecaster.set_data_opt()
        self.load.forecaster.load_model()
        self.network_power = 0

        self.daily_forecasts = {
            "pv_pred": None,
            "load_pred": None,
            "day": None
        }

        self._timestep = 0  # int puro
        self.start = None
        self.timestamp = self.start
        self.episode_length = episode_length
        self.horizon = horizon
        self.start_date = pd.Timestamp(start_date)
        self.end_date = pd.Timestamp(end_date)

        # Define observation and action spaces
        self.observation_space = spaces.Dict({
            "timestep": spaces.Box(0, np.inf, shape=(1,), dtype=int),
            "SOC": spaces.Box(bounds['soc']['min'], bounds['soc']['max'], shape=(1,), dtype=float),
            "pv_power": spaces.Box(self.min_pv, self.max_pv, shape=(1,), dtype=np.float64),
            "load_power": spaces.Box(self.min_load, self.max_load, shape=(1,), dtype=np.float64),
            "pv_pred": spaces.Box(self.min_pv, self.max_pv, shape=(int(self.horizon),), dtype=np.float64),
            "load_pred": spaces.Box(self.min_load, self.max_load, shape=(int(self.horizon),), dtype=np.float64),
            "hour_of_day": spaces.Box(0, 23, shape=(1,), dtype=np.int32),
            "day_of_week": spaces.Box(0, 6, shape=(1,), dtype=np.int32),
            "month": spaces.Box(1, 12, shape=(1,), dtype=np.int32),
        })

        # We have a continous action (a float that takes the current between the range)
        self.action_space = spaces.Box(bounds['applied_current']['min'], bounds['applied_current']['max'])

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        self.window = None
        self.clock = None

        self._render_data = {"SOC": [], "pv_power": [], "load_power": [], "network_power": [], "timestep": [],
                             "applied_current": []}
        self._axes = None
        self._figure = None

    def _get_obs(self):

        current_day = self.timestamp.date()

        # Check if we need to recompute forecasts for a new day
        if self.daily_forecasts["day"] != current_day:
            input_data_pv = self.pv_plant.data.load(self.timestamp, self.pv_plant.forecaster.data_opt['n_back'],
                                                    mode='past')
            input_data_load = self.load.data.load(self.timestamp, self.load.forecaster.data_opt['n_back'], mode='past')

            self.daily_forecasts["pv_pred"] = np.clip(self.pv_plant.forecaster.predict(input_data_pv), self.min_pv, self.max_pv)
            self.daily_forecasts["load_pred"] = np.clip(self.load.forecaster.predict(input_data_load), self.min_load,self.max_load)
            self.daily_forecasts["day"] = current_day


        return {
            "timestep": np.array([self._timestep]),
            "SOC": self.battery.soc,
            "pv_power": np.array([self.pv_plant.get_power(self.start, self._timestep)]),
            "load_power": np.array([self.load.get_power(self.start, self._timestep)]),
            "pv_pred": self.daily_forecasts["pv_pred"],
            "load_pred":self.daily_forecasts["load_pred"],
            "hour_of_day": np.array([self.timestamp.hour], dtype=np.int32),
            "day_of_week": np.array([self.timestamp.dayofweek], dtype=np.int32),
            "month": np.array([self.timestamp.month], dtype=np.int32),
        }

    def _get_info(self):
        return {
             "pv_pred": self.daily_forecasts["pv_pred"],
             "load_pred": self.daily_forecasts["load_pred"],
             "network_power": self.network_power,
             "timestamp": np.array([self.timestamp.value], dtype=np.int64),
             "hour_of_day": self.timestamp.hour,
             "day_of_week": self.timestamp.dayofweek,
             "month": self.timestamp.month,
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._timestep = 0
        n_days = (self.end_date - self.start_date).days + 1
        start_day_offset = np.random.randint(0, n_days)
        self.start = self.start_date + pd.to_timedelta(start_day_offset, unit='d')
        self.timestamp = self.start
        self.network_power = 0
        self.battery.soc = self.np_random.uniform(bounds['soc']['min'], bounds['soc']['max'], size=1)
        self._render_data = {"SOC": [], "pv_power": [], "load_power": [], "network_power": [], "timestep": [],
                             "applied_current": []}

        if self.render_mode == "human":
            self._initialize_plot()

        return self._get_obs(), self._get_info()

    def step(self, action):
        current = np.clip(action, bounds['applied_current']['min'], bounds['applied_current']['max'])
        penalty = 0

        # Penalty for exceeding applied current bounds
        if action < bounds['applied_current']['min'] or action > bounds['applied_current']['max']:
            penalty -= 100

        # Battery power and network power calculations
        battery_power = self.battery.get_power(current)
        load_power = self.load.get_power(self.start, self._timestep)
        pv_power = self.pv_plant.get_power(self.start, self._timestep)
        net_power = load_power - pv_power

        # Penalty for exceeding battery power bounds
        if battery_power < bounds['battery_power']['min'] or battery_power > bounds['battery_power']['max']:
            penalty -= 20

        # Penalty for exceeding network power bounds
        self.network_power = -(battery_power + net_power)
        if self.network_power < bounds['network_power']['min'] or self.network_power > bounds['network_power']['max']:
            penalty -= 20

        # Penalty for exceeding SOC bounds
        if self.battery.soc < bounds['soc']['min'] or self.battery.soc > bounds['soc']['max']:
            penalty -= 20

        self._timestep += 1
        self.timestamp = self.start + pd.Timedelta(minutes=15 * self._timestep)
        self.battery.step(current, step_length=900)

        terminated = self._timestep == self.episode_length
        reward = float(-abs(self.network_power)) + penalty
        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame_line(current)

        return observation, reward, terminated, False, info

    def _initialize_plot(self):
        if self._figure is None or self._axes is None:
            self._figure, self._axes = plt.subplots(figsize=(10, 6))
            plt.ion()

    def _render_frame_line(self, action):
        self._render_data["SOC"].append(int(self.battery.soc[0] * 100))
        self._render_data["pv_power"].append(self.pv_plant.get_power(self.start, self._timestep))
        self._render_data["load_power"].append(self.load.get_power(self.start, self._timestep))
        self._render_data["network_power"].append(self.network_power)
        self._render_data["timestep"].append(self._timestep)
        self._render_data["applied_current"].append(action)

        self._axes.clear()
        self._axes.plot(self._render_data["timestep"], self._render_data["SOC"], label="SOC", color="blue")
        self._axes.plot(self._render_data["timestep"], self._render_data["pv_power"], label="PV Power", color="orange")
        self._axes.plot(self._render_data["timestep"], self._render_data["load_power"], label="Load Power",
                        color="green")
        self._axes.plot(self._render_data["timestep"], self._render_data["network_power"], label="Network Power",
                        color="red")
        self._axes.plot(self._render_data["timestep"], self._render_data["applied_current"], label="Applied Current",
                        color="purple")
        self._axes.legend(loc="upper right")
        self._axes.grid(True)
        plt.pause(0.0001)

    def render(self, action):
        if self.render_mode == "human":
            self._render_frame_line(action)

    def close(self):
        if hasattr(self, "_figure"):
            plt.close(self._figure)


class SimpleBattery:
    def __init__(self):
        self.parameters = param
        self.soc = np.array([10], dtype=np.float64)

    def get_power(self, current):
        voltage = np.clip(current * self.parameters['resistance'] + self.parameters['v_0'], bounds['voltage']['min'],
                          bounds['voltage']['max'])

        power = np.clip((voltage * current) / 1000, bounds['battery_power']['min'], bounds['battery_power']['max'])
        return power

    def step(self, current, step_length):
        self.soc = np.clip(self.soc + step_length * current / (self.parameters['capacity'] * 3600),
                           bounds['soc']['min'], bounds['soc']['max'])


class GridComponent:
    def __init__(self, data, forecaster):
        self.data = data
        self.forecaster = forecaster

    def get_power(self, start_date, timestep):
        return self.data.get_single_value(start_date, timestep)

    def get_predictions(self, start_date):
        input_data = self.data.load(start_date, self.forecaster.data_opt['n_back'],
                                    mode='past')  # prende le predizioni di oggi
        return self.forecaster.predict(input_data)
