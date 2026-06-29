import tensorflow as tf
class TemporalDecayAttention(tf.keras.layers.Layer):
    def __init__(self,d_k=64,beta_init=0.05,**kw): super().__init__(**kw); self.d_k=d_k; self.beta_init=beta_init
    def build(self,shape):
        dh=int(shape[-1]); self.W_k=self.add_weight(name='W_k',shape=(dh,self.d_k),initializer='glorot_uniform'); self.W_v=self.add_weight(name='W_v',shape=(dh,self.d_k),initializer='glorot_uniform'); self.q=self.add_weight(name='q',shape=(self.d_k,),initializer='glorot_uniform')
        raw=float(tf.math.log(tf.math.expm1(tf.constant(self.beta_init))))
        self.raw_beta=self.add_weight(name='raw_beta',shape=(),initializer=tf.keras.initializers.Constant(raw)); super().build(shape)
    def call(self,H):
        K=tf.tensordot(H,self.W_k,axes=1); V=tf.tensordot(H,self.W_v,axes=1); raw=tf.tensordot(K,self.q,axes=1)/tf.sqrt(tf.cast(self.d_k,H.dtype))
        T=tf.shape(H)[1]; delta=tf.cast(T-1-tf.range(T),H.dtype); beta=tf.nn.softplus(self.raw_beta); scores=raw-beta*delta
        att=tf.nn.softmax(scores,axis=1); ctx=tf.reduce_sum(att[...,None]*V,axis=1); return ctx,att,beta
