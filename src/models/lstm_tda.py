import tensorflow as tf
from .tda import TemporalDecayAttention
def build_lstm_tda(window_size=6,input_dim=4,lstm_units=64,lstm_layers=1,d_k=64,dropout=0.2,beta_init=0.05,learning_rate=0.001):
    inp=tf.keras.Input(shape=(window_size,input_dim)); x=inp
    for _ in range(lstm_layers): x=tf.keras.layers.LSTM(lstm_units,return_sequences=True)(x)
    x=tf.keras.layers.Dropout(dropout)(x); ctx,att,beta=TemporalDecayAttention(d_k,beta_init,name='tda')(x); out=tf.keras.layers.Dense(1,activation='sigmoid',name='risk_score')(ctx)
    m=tf.keras.Model(inp,out); m.compile(tf.keras.optimizers.Adam(learning_rate),loss='mse'); return m
