import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, recall_score
from imblearn.over_sampling import SMOTE
from sklearn.neural_network import MLPClassifier


nba_data = pd.read_csv('finalnbastats.csv')

#Distinguishing the target and features columns
x = nba_data.drop(columns = ['All_NBA','Player'])
y = nba_data['All_NBA']

train_split = nba_data['Year'] < 2022
x_train, x_test = x[train_split], x[~train_split]
y_train, y_test = y[train_split], y[~train_split]

#Use SMOTE to handle the imbalance for our ANN model
smote = SMOTE(random_state=35)
x_train_bal, y_train_bal = smote.fit_resample(x_train, y_train)

#ANN model
ann_model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter = 500, random_state = 42)
ann_model.fit(x_train_bal, y_train_bal)

y_pred_ann = ann_model.predict(x_test)

print("ANN Results:")
print("Confusion Matrix:")
print(confusion_matrix(y_test,y_pred_ann))
print("Classification report:")
print(classification_report(y_test, y_pred_ann))
print(f"Accuracy: {accuracy_score(y_test,y_pred_ann):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_ann):.4f}")
print(f"F1 Score: {f1_score(y_test, y_pred_ann):.4f}")

cm = confusion_matrix(y_test, y_pred_ann)

plt.figure(figsize = (6, 5))
sns.heatmap(cm, annot = True, fmt = 'd', cmap = 'Blues',
            xticklabels = ['Not All-NBA', 'All-NBA'],
            yticklabels = ['Not All-NBA', 'All-NBA'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion matrix - All-NBA Prediction')
plt.tight_layout()
plt.show()

data_2025 = pd.read_csv('cleannbastats25.csv')

features = x.columns.tolist()
x_2025 = data_2025[features]

#predict the probablities of the players making all nba
probabilities = ann_model.predict_proba(x_2025)[:, 1]
data_2025['AllNBA_Probability'] = probabilities

threshold = 0.5
data_2025['AllNBA_Prediction'] = (probabilities >= threshold).astype(int)

#filter for players that have played > 65 games
games_rule = 0.79
data_2025 = data_2025[data_2025['G']>= games_rule]


selected_players = data_2025[data_2025['AllNBA_Prediction'] == 1][['Player', "AllNBA_Probability"]]
selected_players = selected_players.sort_values(by='AllNBA_Probability', ascending = False)

print('\n Predicted All-NBA Players for 2025: ')
print(selected_players[['Player','AllNBA_Probability']])
