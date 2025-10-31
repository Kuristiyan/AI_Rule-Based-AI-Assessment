import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv('diabetes_health_indicators_cleaned.csv')
target_variable = df['diabetes_binary']


rule1 = {'smoker':1,
      'physactivity':1,
      'fruits':1,
      'veggies':1,
      'hvyalcoholconsump':2,
      'age':3,
      'sex':1,
      'diffwalk':2}
age_thresh = 9
ai1_thresh = 6

df['ai1_score'] = (df['smoker']*rule1['smoker'] +
                   (~df['physactivity'].astype(bool))*rule1['physactivity'] +
                   (~df['fruits'].astype(bool))*rule1['fruits'] +
                   (~df['veggies'].astype(bool))*rule1['veggies'] +
                   df['hvyalcoholconsump']*rule1['hvyalcoholconsump'] +
                   (df['age']>=age_thresh)*rule1['age'] +
                   df['sex']*rule1['sex'] +
                   df['diffwalk']*rule1['diffwalk'])

rule2 = {'highbp':3,
      'highchol':2,
      'bmi':3,
      'stroke':3,
      'heartdiseaseorattack':3,
      'genhlth':2,
      'menthlth':1,
      'physhlth':1}
bmi_thresh = 30
gh_thresh = 4
mhph_thresh = 15
ai2_thresh = 8

df['ai2_score'] = (df['highbp']*rule2['highbp'] +
                   df['highchol']*rule2['highchol'] +
                   (df['bmi']>=bmi_thresh)*rule2['bmi'] +
                   df['stroke']*rule2['stroke'] +
                   df['heartdiseaseorattack']*rule2['heartdiseaseorattack'] +
                   (df['genhlth']>=gh_thresh)*rule2['genhlth'] +
                   (df['menthlth']>=mhph_thresh)*rule2['menthlth'] +
                   (df['physhlth']>=mhph_thresh)*rule2['physhlth'])

compound1 = (df['age']>=age_thresh) & (df['bmi']>=bmi_thresh)
df.loc[compound1, ['ai1_score','ai2_score']] += 2

compound2 = (df['highbp']==1) & (df['highchol']==1)
df.loc[compound2, 'ai2_score'] += 2

df['ai1_pred'] = (df['ai1_score'] >= ai1_thresh).astype(int)
df['ai2_pred'] = (df['ai2_score'] >= ai2_thresh).astype(int)

target_predict1 = df['ai1_pred']
target_predict2 = df['ai2_pred']

def metrics(target_variable, y_pred, model_name):
    return {
        "Model": model_name,
        "Accuracy": accuracy_score(target_variable, y_pred),
        "Precision": precision_score(target_variable, y_pred, zero_division=0),
        "Recall": recall_score(target_variable, y_pred, zero_division=0),
        "F1 Score": f1_score(target_variable, y_pred, zero_division=0)
    }

results_df = pd.DataFrame([
    metrics(target_variable, target_predict1, "AI1 (Lifestyle)"),
    metrics(target_variable, target_predict2, "AI2 (Medical)")
]).set_index('Model').round(4)

print("\nFinal Evaluation Metrics:\n", results_df)

plot_df = results_df.T
colors = ['#1f77b4','#ff7f0e']

ax1 = results_df.loc[['AI1 (Lifestyle)']].T.plot(kind='barh', figsize=(8,4), color='#1f77b4', legend=False)
ax1.set_xlim(0,1); ax1.set_xlabel('Score'); ax1.set_ylabel('Metric')
ax1.set_title('AI1 (Lifestyle) Performance'); ax1.grid(axis='x', linestyle='--', alpha=0.7)
for p in ax1.patches:
    ax1.annotate(f'{p.get_width():.4f}', (p.get_width(), p.get_y() + p.get_height()/2),
                 ha='left', va='center', fontsize=8)
plt.tight_layout() 
plt.savefig('ai1_horizontal.png', dpi=300)
plt.show()

ax2 = results_df.loc[['AI2 (Medical)']].T.plot(kind='barh', figsize=(8,4), color='#ff7f0e', legend=False)
ax2.set_xlim(0,1); ax2.set_xlabel('Score'); ax2.set_ylabel('Metric')
ax2.set_title('AI2 (Medical) Performance'); ax2.grid(axis='x', linestyle='--', alpha=0.7)
for p in ax2.patches:
    ax2.annotate(f'{p.get_width():.4f}', (p.get_width(), p.get_y() + p.get_height()/2),
                 ha='left', va='center', fontsize=8)
plt.tight_layout()
plt.savefig('ai2_horizontal.png', dpi=300) 
plt.show()


ax = plot_df.plot(kind='barh', figsize=(10,6), color=colors)
ax.set_xlim(0,1)
ax.set_xlabel('Score')
ax.set_ylabel('Metric')
ax.set_title('AI Performance Comparison')
ax.grid(axis='x', linestyle='--', alpha=0.7)

for p in ax.patches:
    ax.annotate(f'{p.get_width():.4f}', (p.get_width(), p.get_y() + p.get_height()/2),
                ha='left', va='center', fontsize=8)

plt.tight_layout()
plt.savefig('ai_metrics_combined_horizontal.png', dpi=300)
plt.show()

