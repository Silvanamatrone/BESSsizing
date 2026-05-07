import pandas as pd

## MICROGRID MODEL

parameters = {
    'delta_v': 20,  # V
    'resistance': 0.1,  # Ohm
    'capacity': 94,  # Ah
    'v_0': 723,  # V
    'eta_batt': 0.99,
    'eta_inv': 0.97,
    'inv_max_out': 56,
}

# eta_PV = pd.read_csv('grid/grid_data_sheets/PV_inverter_efficiency_curve.csv',
# sep=";")

# eta_inv = pd.read_csv('grid/grid_data_sheets/battery_inverter_efficiency_curve.csv',
# sep=";")

initial_states = {'soc': 0.5,
                  'time': 0}

bounds = {'voltage': {'max': 822, 'min': 634},
          'applied_current': {'max': 36, 'min': -36},
          'soc': {'max': 0.85, 'min': 0.25},
          'network_power': {'max': 40, 'min': -40},
          'battery_power': {'max': 30, 'min': -30},
          }
