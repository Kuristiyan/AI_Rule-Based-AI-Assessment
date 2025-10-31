import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv('diabetes_health_indicators_cleaned.csv') # Reading the dataset
target_variable = df['diabetes_binary'] # Extract the priority variable


rule1 = {'smoker':1,
      'physactivity':1,
      'fruits':1,
      'veggies':1,
      'hvyalcoholconsump':2,
      'age':3,
      'sex':1,
      'diffwalk':2} # Assigns weights to these behavioral variables
age_thresh = 9 # Minimum age
ai1_thresh = 6 # Minimum total score

df['ai1_score'] = (df['smoker']*rule1['smoker'] +
                   (~df['physactivity'].astype(bool))*rule1['physactivity'] +
                   (~df['fruits'].astype(bool))*rule1['fruits'] +
                   (~df['veggies'].astype(bool))*rule1['veggies'] +
                   df['hvyalcoholconsump']*rule1['hvyalcoholconsump'] +
                   (df['age']>=age_thresh)*rule1['age'] +
                   df['sex']*rule1['sex'] +
                   df['diffwalk']*rule1['diffwalk']) # Calculates AI 1 score

rule2 = {'highbp':3,
      'highchol':2,
      'bmi':3,
      'stroke':3,
      'heartdiseaseorattack':3,
      'genhlth':2,
      'menthlth':1,
      'physhlth':1} # Assigns weights to these medical variables
bmi_thresh = 30 # BMI minimum risky score
gh_thresh = 4 # General health minimum risky 
mhph_thresh = 15 # Mental and Physical health minimum risky scores
ai2_thresh = 8 # Minimum total score

df['ai2_score'] = (df['highbp']*rule2['highbp'] +
                   df['highchol']*rule2['highchol'] +
                   (df['bmi']>=bmi_thresh)*rule2['bmi'] +
                   df['stroke']*rule2['stroke'] +
                   df['heartdiseaseorattack']*rule2['heartdiseaseorattack'] +
                   (df['genhlth']>=gh_thresh)*rule2['genhlth'] +
                   (df['menthlth']>=mhph_thresh)*rule2['menthlth'] +
                   (df['physhlth']>=mhph_thresh)*rule2['physhlth']) # Calculates AI 2 score

compound1 = (df['age']>=age_thresh) & (df['bmi']>=bmi_thresh) # Compounding rules
df.loc[compound1, ['ai1_score','ai2_score']] += 2 # Adding the score to both AIs

compound2 = (df['highbp']==1) & (df['highchol']==1) # Compounding rules
df.loc[compound2, 'ai2_score'] += 2 # Adding the score AI 2

df['ai1_pred'] = (df['ai1_score'] >= ai1_thresh).astype(int) # Creates a binary prediction for AI 1
df['ai2_pred'] = (df['ai2_score'] >= ai2_thresh).astype(int) # Creates a binary prediction for AI 2

target_predict1 = df['ai1_pred']
target_predict2 = df['ai2_pred']

def metrics(target_variable, y_pred, model_name): # Defining Metrics Functions
    return {
        "Model": model_name,
        "Accuracy": accuracy_score(target_variable, y_pred),
        "Precision": precision_score(target_variable, y_pred, zero_division = 0),
        "Recall": recall_score(target_variable, y_pred, zero_division = 0),
        "F1 Score": f1_score(target_variable, y_pred, zero_division = 0) # Avoids errors when division by zero occurs
    }

results_df = pd.DataFrame([
    metrics(target_variable, target_predict1, "AI1 (Lifestyle)"),
    metrics(target_variable, target_predict2, "AI2 (Medical)")
]).set_index('Model').round(4) # Evaluates both models

print("\nFinal Evaluation Metrics:\n", results_df) # Print Results

plot_df = results_df.T
colors = ['#1f77b4','#ff7f0e']


# AI 1 Performance Plot
ai1p = results_df.loc[['AI1 (Lifestyle)']].T.plot(kind='barh', figsize=(8,4), color='#1f77b4', legend=False)
ai1p.set_xlim(0,1); ai1p.set_xlabel('Score'); ai1p.set_ylabel('Metric')
ai1p.set_title('AI1 (Lifestyle) Performance'); ai1p.grid(axis='x', linestyle='--', alpha=0.7)
for p in ai1p.patches:
    ai1p.annotate(f'{p.get_width():.4f}', (p.get_width(), p.get_y() + p.get_height()/2),
                 ha='left', va='center', fontsize=8)
plt.tight_layout() 
plt.savefig('ai1_horizontal.png', dpi=300)
plt.show()

# AI 2 Performance Plot
ai2p = results_df.loc[['AI2 (Medical)']].T.plot(kind='barh', figsize=(8,4), color='#ff7f0e', legend=False)
ai2p.set_xlim(0,1); ai2p.set_xlabel('Score'); ai2p.set_ylabel('Metric')
ai2p.set_title('AI2 (Medical) Performance'); ai2p.grid(axis='x', linestyle='--', alpha=0.7)
for p in ai2p.patches:
    ai2p.annotate(f'{p.get_width():.4f}', (p.get_width(), p.get_y() + p.get_height()/2),
                 ha='left', va='center', fontsize=8)
plt.tight_layout()
plt.savefig('ai2_horizontal.png', dpi=300) 
plt.show()

# Combined Comparison Plot
aip = plot_df.plot(kind='barh', figsize=(10,6), color=colors)
aip.set_xlim(0,1)
aip.set_xlabel('Score')
aip.set_ylabel('Metric')
aip.set_title('AI Performance Comparison')
aip.grid(axis='x', linestyle='--', alpha=0.7)

for p in aip.patches:
    aip.annotate(f'{p.get_width():.4f}', (p.get_width(), p.get_y() + p.get_height()/2),
                ha='left', va='center', fontsize=8)

plt.tight_layout()
plt.savefig('ai_metrics_combined_horizontal.png', dpi=300)
plt.show()

