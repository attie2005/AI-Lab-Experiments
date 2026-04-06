import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

data = {
    'StudyHours': [5,2,6,1,4,3,7,2],
    'Attendance': [85,50,90,40,75,65,95,55],
    'Assignments': [1,0,1,0,1,0,1,0],
    'Sleep': [7,5,7,4,6,6,8,5]
}

df = pd.DataFrame(data)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("Reduced Data:\n", X_pca)
print("Explained Variance:", pca.explained_variance_ratio_)