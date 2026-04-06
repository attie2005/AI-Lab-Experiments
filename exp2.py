import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# -------- AGENT DEFINITION --------
class SalaryPredictionAgent:
    
    def __init__(self):
        self.model = LinearRegression()
    
    def train(self, X, y):
        self.model.fit(X, y)
    
    def predict(self, experience):
        return self.model.predict([[experience]])[0]

# -------- ENVIRONMENT (DATASET) --------
data = {
    'Experience': [1,2,3,4,5,6,7,8,9,10],
    'Salary': [30000,35000,40000,50000,60000,70000,80000,90000,100000,110000]
}

df = pd.DataFrame(data)

X = df[['Experience']]
y = df['Salary']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# -------- AGENT TRAINING --------
agent = SalaryPredictionAgent()
agent.train(X_train, y_train)

# -------- AGENT PREDICTION --------
predictions = agent.model.predict(X_test)

print("Predicted Salary for 5 years experience:", agent.predict(5))

# -------- PERFORMANCE --------
print("MSE:", mean_squared_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))