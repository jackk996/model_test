def set_global_seed(seed):
    import os, random, numpy as np, tensorflow as tf
    os.environ['PYTHONHASHSEED']=str(seed); os.environ['TF_DETERMINISTIC_OPS']='1'; random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
