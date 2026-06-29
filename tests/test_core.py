import numpy as np, pandas as pd, tensorflow as tf
from src.data.schema import INDICATOR_COLUMNS
from src.data.synthetic_generator import generate_synthetic_data
from src.data.validation import validate_dataframe
from src.data.sequence_builder import build_sequences
from src.features.temporal_weighted_pca import TemporalWeightedPCA
from src.models.tda import TemporalDecayAttention
from src.explainability.control_rules import risk_level
from src.explainability.risk_trace import explain_prediction

def test_indicator_columns_and_validation():
    df=generate_synthetic_data(projects=1,subsystems=1,periods=8)
    assert all(c in df.columns for c in INDICATOR_COLUMNS)
    r=validate_dataframe(df)
    assert r.duplicate_records==0 and not r.missing_columns

def test_sequences_do_not_cross_entities():
    df=generate_synthetic_data(projects=1,subsystems=2,periods=8)
    feats=[f'f{i}' for i in range(4)]
    for i,c in enumerate(feats): df[c]=i
    X,y,meta=build_sequences(df,feats,window_size=3)
    assert X.shape[0]==8
    assert all(m['subsystem_id'] in {'S01','S02'} for m in meta)

def test_pca_output_dimension_and_variance():
    df=generate_synthetic_data(projects=1,subsystems=1,periods=20)
    X=df[INDICATOR_COLUMNS].to_numpy(float)
    p=TemporalWeightedPCA(n_components=4).fit(X,df['month'])
    Z=p.transform(X)
    assert Z.shape[1]==4
    assert p.get_explained_variance_ratio().sum() <= 1.000001

def test_tda_properties_and_gradients():
    layer=TemporalDecayAttention(d_k=4,beta_init=.05)
    H=tf.ones((2,6,3))
    with tf.GradientTape() as tape:
        ctx,att,beta=layer(H); loss=tf.reduce_sum(ctx)+tf.reduce_sum(att)+beta
    grads=tape.gradient(loss,layer.trainable_variables)
    assert ctx.shape==(2,4) and att.shape==(2,6)
    np.testing.assert_allclose(tf.reduce_sum(att,axis=1).numpy(), np.ones(2), rtol=1e-6)
    assert beta.numpy()>0
    assert att.numpy()[0,-1] >= att.numpy()[0,0]
    assert all(g is not None for g in grads)

def test_risk_boundaries():
    assert risk_level(0)=='低风险'; assert risk_level(.25)=='中风险'; assert risk_level(.5)=='高风险'; assert risk_level(.75)=='极高风险'; assert risk_level(1)=='极高风险'

def test_top3_indicators_from_correct_loadings():
    preds=[.6]; meta=[{'project_id':'P','subsystem_id':'S','target_month':'2020-08','input_months':['2020-01','2020-02','2020-03']}]
    att=np.array([[.2,.7,.1]]); pca=np.array([[[1,2,3,4],[4,1,0,0],[0,0,0,0]]],float)
    load=np.zeros((20,4)); load[5,0]=9; load[3,0]=-8; load[7,0]=7
    out,_,_=explain_prediction(0,preds,meta,att,pca,load,INDICATOR_COLUMNS)
    assert [x['indicator'] for x in out['top3_indicators']]==[INDICATOR_COLUMNS[5],INDICATOR_COLUMNS[3],INDICATOR_COLUMNS[7]]

def test_synthetic_label_not_reproduction():
    df=generate_synthetic_data(projects=1,subsystems=1,periods=2)
    assert set(df['data_label'])=={'synthetic_demo'}
