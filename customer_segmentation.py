import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

df = pd.read_csv("Mall_Customers.csv")
print(" Dataset Loaded Successfully!\n")

print("🧾 First 5 rows:")
print(df.head(), "\n")

def luxury_score(row):
    income = row['Annual Income (k$)']
    spending = row['Spending Score (1-100)']
    if income >= 75 and spending >= 70:
        return "High"
    elif income >= 50 and spending >= 50:
        return "Medium"
    else:
        return "Low"

df['LuxuryBuyerScore'] = df.apply(luxury_score, axis=1)

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
kmeans = KMeans(n_clusters=5, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

print(" Sample with LuxuryBuyerScore & Cluster:")
print(df[['CustomerID', 'Gender', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)', 'LuxuryBuyerScore', 'Cluster']].head(), "\n")

df.to_csv("Clustered_Customers.csv", index=False)
print(" Result saved to 'Clustered_Customers.csv'.")

plt.figure(figsize=(8, 6))
colors = ['red', 'blue', 'green', 'orange', 'purple']
for i in range(5):
    plt.scatter(X[df['Cluster'] == i]['Annual Income (k$)'],
                X[df['Cluster'] == i]['Spending Score (1-100)'],
                s=80, c=colors[i], label=f'Cluster {i}')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
            s=200, c='black', marker='X', label='Centroids')
plt.title('Customer Segments by Income & Spending')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
