import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

nba_data = pd.read_csv("finalnbastats.csv")

#Setting the features and target columns
x = nba_data.drop(columns = ['All_NBA','Player'])
y = nba_data['All_NBA']

#splitting the data int training and test set
train_split = nba_data['Year'] < 2022
x_train, x_test = x[train_split], x[~train_split]
y_train, y_test = y[train_split], y[~train_split]

#To handle imbalance I am using SMOTE
smote = SMOTE()
x_train_bal, y_train_bal = smote.fit_resample(x_train, y_train)

#Random Forest training model
rf_model = RandomForestClassifier(n_estimators = 100, class_weight='balanced', random_state=40)
rf_model.fit(x_train, y_train)

y_pred_rf = rf_model.predict(x_test)

print("Random Forest Results")
print("\n Confusion Matrix:")
print(confusion_matrix(y_test,(y_pred_rf)))
print("\n Classification Report:")
print(classification_report(y_test, y_pred_rf, digits =4))
print(f"Accuracy: {accuracy_score(y_test,y_pred_rf):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_rf):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_rf):.4f}")
print(f"F1 Score: {f1_score(y_test, y_pred_rf):.4f}")

data_2025 = pd.read_csv('cleannbastats25.csv')

features = x.columns.tolist()
x_2025 = data_2025[features]

#i want to be able to predict the probability that a player is selected for All_NBA
probabilities = rf_model.predict_proba(x_2025)[:, 1]
data_2025['ALLNBA_Probability'] = probabilities

threshold = 0.35
data_2025['ALLNBA_Prediction'] = (probabilities >= threshold).astype(int)

selected_players = data_2025[data_2025['ALLNBA_Prediction']==1][['Player','ALLNBA_Probability']]
selected_players = selected_players.sort_values(by = 'ALLNBA_Probability', ascending=False)

print("\n Predicted All-NBA Players for 2025:")
print(selected_players)

