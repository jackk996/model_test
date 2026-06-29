import tensorflow as tf
class AdditiveAttention(tf.keras.layers.Layer):
    def build(self,shape): self.d=tf.keras.layers.Dense(1); super().build(shape)
    def call(self,H): w=tf.nn.softmax(tf.squeeze(self.d(H),-1),axis=1); return tf.reduce_sum(H*w[...,None],axis=1)
def build_model(name, window_size=6,input_dim=4,lstm_units=64,lstm_layers=1,dropout=0.2,learning_rate=0.001):
    inp=tf.keras.Input(shape=(window_size,input_dim)); x=inp
    if name=='bp': x=tf.keras.layers.Flatten()(x); x=tf.keras.layers.Dense(64,activation='relu')(x); x=tf.keras.layers.Dropout(dropout)(x)
    elif name=='lstm':
        for i in range(lstm_layers): x=tf.keras.layers.LSTM(lstm_units,return_sequences=i<lstm_layers-1)(x)
        x=tf.keras.layers.Dropout(dropout)(x)
    elif name=='lstm_am':
        for _ in range(lstm_layers): x=tf.keras.layers.LSTM(lstm_units,return_sequences=True)(x)
        x=AdditiveAttention()(x)
    elif name=='lstm_sa':
        for _ in range(lstm_layers): x=tf.keras.layers.LSTM(lstm_units,return_sequences=True)(x)
        att=tf.keras.layers.Attention(use_scale=True)([x,x]); x=tf.reduce_mean(att,axis=1)
    else: raise ValueError(name)
    out=tf.keras.layers.Dense(1,activation='sigmoid')(x); m=tf.keras.Model(inp,out); m.compile(tf.keras.optimizers.Adam(learning_rate),loss='mse'); return m
