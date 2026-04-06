import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

data = {
    'Income': [20,25,30,60,65,70,100,105],
    'Spending': [30,35,40,60,65,70,90,95]
}

df = pd.DataFrame(data)

X = df[['Income','Spending']]

model = KMeans(n_clusters=3, random_state=0)
labels = model.fit_predict(X)

df['Cluster'] = labels

print(df)

print("Silhouette Score:", silhouette_score(X, labels))