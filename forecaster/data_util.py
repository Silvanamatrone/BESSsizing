import pandas as pd
import numpy as np
from pandas import concat
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler


# convert series to supervised learning
def series_to_supervised(df, out_col, n_in=1, n_out=1, lag=0, dropnan=True):
    # frame as supervised learning
    n_vars = 1 if type(df) is pd.Series else df.shape[1]
    cols, names = list(), list()
    # input sequence (t-n, ... t-1)
    for i in range(n_in, 0, -1):
        cols.append(df.shift(i))
        names += [('var%d(t-%d)' % (j + 1, i)) for j in range(n_vars)]
    # forecast sequence (t+l, t+l+1, ... t+l+n)
    df_out = df[out_col]
    n_vars = 1 if type(df_out) is pd.Series else df_out.shape[1]
    for i in range(lag, n_out + lag):
        cols.append(df_out.shift(-i))
        names += [('out%d(t+%d)' % (j + 1, i)) for j in range(n_vars)]
    # put it all together
    agg = concat(cols, axis=1)
    agg.columns = names
    # drop rows with NaN values
    if dropnan:
        agg.dropna(inplace=True)
    return agg


# transform series into train and test sets for supervised learning
def prepare_data_train(data, data_opt):
    # extract raw values
    reframed = series_to_supervised(df=data, out_col=data_opt['out_col'], n_in=data_opt['n_back'],
                                    n_out=data_opt['n_timesteps'], lag=data_opt['lag'])
    input_col = [col for col in reframed.columns if '-' in col]
    output_col = [col for col in reframed.columns if '+' in col]

    df_X, df_y = reframed.loc[:, input_col].values, reframed.loc[:, output_col].values

    # scaler_X = MinMaxScaler(feature_range=(0, 1))
    # scaler_y = MinMaxScaler(feature_range=(0, 1))

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    df_X = scaler_X.fit_transform(df_X)

    df_y = scaler_y.fit_transform(df_y)

    df_X = df_X.reshape((reframed.shape[0], data_opt['n_back'], data_opt['n_features']))

    return df_X, df_y, scaler_X, scaler_y


# transform series into train and test sets for supervised learning
def prepare_data_test(data, scaler_X, data_opt, dropnan=False):
    # extract raw values
    reframed = series_to_supervised(df=data, out_col=data_opt['out_col'], n_in=data_opt['n_back'],
                                    n_out=data_opt['n_timesteps'], lag=data_opt['lag'], dropnan=dropnan)
    input_col = [col for col in reframed.columns if '-' in col]
    output_col = [col for col in reframed.columns if '+' in col]
    # output_col = list(set(reframed.columns) - set(input_col))
    reframed.dropna(subset=input_col)
    df_X, dft_y = reframed.loc[:, input_col].values, reframed.loc[:, output_col]

    df_X = scaler_X.transform(df_X)

    # test_y = scaler_y.transform(test_y)
    # reshape input to be 3D [samples, timesteps, features]
    df_X = df_X.reshape((reframed.shape[0], data_opt['n_back'], data_opt['n_features']))

    return df_X, reframed[output_col]
