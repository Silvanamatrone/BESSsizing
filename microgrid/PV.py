import pandas as pd


class PVData:
    caso_studio = "bibbiena"

    def __init__(self, data_path="../data/dati_input/dataset_PV_storico.csv"):
        self.data_path = data_path
        self.data = pd.read_csv(self.data_path)
        self.data['Time'] = pd.to_datetime(self.data['Time'])
        self.data.set_index('Time', inplace=True)
        self.data = self.data.sort_index()

    def load(self, start_time, n_steps=None, mode='past'):
        start_time = pd.Timestamp(start_time)

        # Trova il timestamp più vicino
        if start_time not in self.data.index:
            idx = self.data.index.searchsorted(start_time)
            if idx >= len(self.data):
                idx = len(self.data) - 1
            start_time = self.data.index[idx]

        if mode == 'past':
            idx = self.data.index.get_loc(start_time)
            start_idx = max(0, idx - n_steps)
            return self.data.iloc[start_idx:idx]
        elif mode == 'future':
            end_time = start_time + pd.Timedelta(minutes=15 * n_steps)
            return self.data.loc[start_time:end_time - pd.Timedelta(minutes=15)]

    def max_value(self):
        return self.data['PV_aggr'].max()

    def min_value(self):
        return self.data['PV_aggr'].min()

    def get_single_value(self, date, timestep=0):
        """
        Restituisce il valore di potenza PV corrispondente a un certo giorno e timestep.
        """
        target_time = pd.Timestamp(date) + pd.Timedelta(minutes=15 * int(timestep))

        if target_time not in self.data.index:
            idx = self.data.index.searchsorted(target_time)
            if idx >= len(self.data):
                idx = len(self.data) - 1
            target_time = self.data.index[idx]

        # Restituisci il valore PV
        return float(self.data.loc[target_time, "PV_aggr"])



