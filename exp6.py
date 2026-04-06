import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

data = {
    'Income': [25,40,60,80,100],
    'CreditScore': [600,650,700,750,800],
    'Approved': [0,0,1,1,1]
}

df = pd.DataFrame(data)

X = df[['Income','CreditScore']]
y = df['Approved']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))