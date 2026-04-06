import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = {
    'StudyHours': [5,2,6,1,4,3,7,2],
    'Attendance': [85,50,90,40,75,65,95,55],
    'Assignments': [1,0,1,0,1,0,1,0],
    'Sleep': [7,5,7,4,6,6,8,5],
    'Result': ['Pass','Fail','Pass','Fail','Pass','Fail','Pass','Fail']
}

df = pd.DataFrame(data)

X = df[['StudyHours','Attendance','Assignments','Sleep']]
y = df['Result']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

knn_pred = knn.predict(X_test)

print("KNN Accuracy:", accuracy_score(y_test, knn_pred))
dt = DecisionTreeClassifier()
dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

print("Decision Tree Accuracy:", accuracy_score(y_test, dt_pred))