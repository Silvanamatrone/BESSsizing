import numpy as np


class Storage:
    def __init__(self, SOC, dt):
        # Parameters
        self.eta_charge = 1
        self.eta_discharge = 1
        self.Capacity = 40 # kWh
        # Constraints
        self.Pbatt_max = 4 # kW
        self.SOC_min = 0.2
        self.SOC_max = 0.85
        # Variables
        self.SOC = np.clip(SOC, self.SOC_min, self.SOC_max)
        self.dt = dt

    def update(self, Pbatt):
        self.SOC += (self.eta_charge/self.Capacity)*np.maximum(0, Pbatt)*self.dt +\
                    (1/self.eta_discharge/self.Capacity)*min(0, Pbatt)*self.dt
        return self.SOC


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
    def __init__(self, power_vector, predicted_power_vector):
        self.power_vector = power_vector
        self.predicted_power_vector = predicted_power_vector

    def get_power(self, time_step, start):
        return self.power_vector[int(time_step + start)]

    def get_predictions(self, time_step, start, interval):
        return self.predicted_power_vector[int(time_step + start):int(time_step + start) + interval]