import pandas as pd


class DemandData:
    caso_studio = "bibbiena"

    def __init__(self, data_path="../data/dati_input/dataset_carico_storico.csv"):
        self.data_path = data_path
        self.data = pd.read_csv(self.data_path)
        self.data['Time'] = pd.to_datetime(self.data['Time'])
        self.data.set_index('Time', inplace=True)
        self.data = self.data.sort_index()

    def load(self, start_time, n_steps=None, mode='past'):
        """
        Estrae un blocco di dati storici (passati o futuri) rispetto a uno start_time.
        """
        start_time = pd.Timestamp(start_time)

        # Trova l’indice più vicino
        if start_time not in self.data.index:
            idx = self.data.index.searchsorted(start_time)
            if idx >= len(self.data):
                idx = len(self.data) - 1
            start_time = self.data.index[idx]

        if mode == 'past':
            idx = self.data.index.get_loc(start_time)

            # Se ci sono duplicati, prendi l'inizio dello slice
            if isinstance(idx, slice):
                idx = idx.start

            start_idx = max(0, idx - n_steps)
            return self.data.iloc[start_idx:idx]

        elif mode == 'future':
            end_time = start_time + pd.Timedelta(minutes=15 * n_steps)
            return self.data.loc[start_time:end_time - pd.Timedelta(minutes=15)]

    def max_value(self):
        """Ritorna il valore massimo di carico."""
        return self.data['Carico_energia'].max()

    def min_value(self):
        """Ritorna il valore minimo di carico."""
        return self.data['Carico_energia'].min()

    def get_single_value(self, date, timestep=0):
        """
        Restituisce il valore di carico corrispondente a una certa data e timestep.

        Parameters
        ----------
        date : str o pd.Timestamp
            Giorno di riferimento (es. '2024-01-11')
        timestep : int
            Numero di intervalli da 15 minuti dopo la mezzanotte (0 = 00:00, 1 = 00:15, ecc.)
        """
        target_time = pd.Timestamp(date) + pd.Timedelta(minutes=15 * int(timestep))

        if target_time not in self.data.index:
            idx = self.data.index.searchsorted(target_time)
            if idx >= len(self.data):
                idx = len(self.data) - 1
            target_time = self.data.index[idx]

        return self.data.loc[target_time, 'Carico_energia']
