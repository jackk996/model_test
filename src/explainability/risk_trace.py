import json, numpy as np
from .control_rules import risk_level, recommended_actions
def explain_prediction(sample_id, predictions, metadata, attention_weights, pca_features, loadings, indicator_names):
    score=float(predictions[sample_id]); level=risk_level(score); att=np.asarray(attention_weights[sample_id],float); months=metadata[sample_id]['input_months']; order=np.argsort(att)[::-1]
    crit=[months[order[0]]];
    if len(order)>1 and att[order[0]]-att[order[1]]<0.05: crit.append(months[order[1]])
    F=np.asarray(pca_features[sample_id][order[0]],float); contrib=np.abs(F)/(np.abs(F).sum() or 1); k=int(np.argmax(contrib)); loads=np.asarray(loadings)[:,k]; top=np.argsort(np.abs(loads))[::-1][:3]
    out={**metadata[sample_id],'predicted_score':score,'risk_level':level,'critical_months':crit,'attention_weights':dict(zip(months,att.tolist())),'dominant_component':k+1,'component_contributions':contrib.tolist(),'top3_indicators':[{'indicator':indicator_names[i],'loading':float(loads[i])} for i in top],'recommended_actions':recommended_actions(score)}
    md=f"# 风险溯源报告\n\n预测风险评分：{score:.4f}（{level}）\n\n关键月份：{', '.join(crit)}\n\n主导主成分：PC{k+1}\n"
    return out, md, json.dumps(out,ensure_ascii=False,indent=2)
