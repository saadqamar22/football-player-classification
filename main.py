import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os

os.makedirs('results', exist_ok=True)

print("⚽ FOOTBALL PLAYER ROLE CLASSIFICATION")

print("\n STEP 1: Loading Data...")
print("-" * 60)

# Read the CSV file
df = pd.read_csv('data/players.csv')

print(f" Loaded {len(df)} players")
print(f"\nFirst few players:")
print(df.head())

print(f"\nData info:")
print(df.info())

print("\n STEP 2: Defining Features...")
print("-" * 60)

# Simple features for dummy data
features = ['goals', 'assists', 'passes', 'tackles']
# Check if all features exist
for feature in features:
    if feature not in df.columns:
        print(f"Error: {feature} not found in data!")
        exit()

print(f" Selected features: {features}")


print("\n STEP 3: Preparing Data...")
print("-" * 60)

# Get feature data
X = df[features].copy()

# Fill missing values with median
for col in features:
    if X[col].isnull().sum() > 0:
        median_val = X[col].median()
        X[col].fillna(median_val, inplace=True)

X = X.dropna()
print(f" Data prepared: {len(X)} players with complete data")


print("\n STEP 4: Standardizing Data...")
print("-" * 60)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(" Data standardized!")


print("\n STEP 5: Finding Optimal Clusters (Elbow Method)...")
print("-" * 60)

inertias = []
k_range = range(2, 9)  

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    print(f"  • k={k}: inertia={kmeans.inertia_:.2f}")

plt.figure(figsize=(12, 6))
plt.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters (k)', fontsize=12)
plt.ylabel('Inertia (Lower is Better)', fontsize=12)
plt.title('Elbow Method: Finding Optimal Number of Clusters', fontsize=14)
plt.grid(True, alpha=0.3)
plt.savefig('results/elbow_method.png', dpi=300, bbox_inches='tight')
print("\n Elbow plot saved to 'results/elbow_method.png'")
plt.close()

optimal_k = 3
print(f"\nUsing k={optimal_k} clusters (Playmakers, Finishers, Defenders)")


print("\n STEP 6: Applying K-Means Clustering...")
print("-" * 60)

kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

df_filtered = df.iloc[X.index].copy()
df_filtered['cluster'] = clusters

print(f" Clustering complete!")
print(f"\nCluster distribution:")
print(df_filtered['cluster'].value_counts().sort_index())


print("\n  STEP 7: Assigning Roles to Clusters...")
print("-" * 60)


cluster_stats = df_filtered.groupby('cluster')[features].mean()

role_mapping = {}

for cluster_id in cluster_stats.index:
    stats = cluster_stats.loc[cluster_id]
    
    print(f"\nCluster {cluster_id}:")
    print(f"  • Goals: {stats['goals']:.2f}")
    print(f"  • Assists: {stats['assists']:.2f}")
    print(f"  • Passes: {stats['passes']:.2f}")
    print(f"  • Tackles: {stats['tackles']:.2f}")
    
    
    if stats['tackles'] > 50:  # Defenders have very high tackles
        role = "Defender"
    elif stats['goals'] > 10 and stats['assists'] < 8:  # Finishers have high goals, low assists
        role = "Finisher"
    elif stats['assists'] > 8 and stats['passes'] > 500:  # Playmakers have high assists and passes
        role = "Playmaker"
    elif stats['goals'] > stats['assists'] and stats['goals'] > stats['tackles']:
        role = "Finisher"
    elif stats['assists'] > stats['goals'] and stats['passes'] > 400:
        role = "Playmaker"
    else:
        role = "Defender"
    
    role_mapping[cluster_id] = role
    print(f"  → Role: {role}")


df_filtered['role'] = df_filtered['cluster'].map(role_mapping)

print(f"\n Roles assigned!")
print(f"\nRole distribution:")
print(df_filtered['role'].value_counts())


print("\n STEP 8: Creating Visualizations...")
print("-" * 60)

# PCA for 2D visualization
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X_scaled)

df_filtered['pca_1'] = X_2d[:, 0]
df_filtered['pca_2'] = X_2d[:, 1]

# Create visualization
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Plot 1: Show clusters
scatter1 = axes[0].scatter(df_filtered['pca_1'], df_filtered['pca_2'], 
                          c=df_filtered['cluster'], cmap='viridis', 
                          alpha=0.7, s=100, edgecolors='black', linewidth=1)
axes[0].set_xlabel('First Principal Component', fontsize=11)
axes[0].set_ylabel('Second Principal Component', fontsize=11)
axes[0].set_title('Player Clusters (K-Means)', fontsize=13, fontweight='bold')
axes[0].grid(True, alpha=0.3)
plt.colorbar(scatter1, ax=axes[0])

# Plot 2: Show roles with colors
role_colors = {
    'Playmaker': '#3498db',  # Blue
    'Finisher': '#e74c3c',   # Red
    'Defender': '#2ecc71'    # Green
}

for role in df_filtered['role'].unique():
    mask = df_filtered['role'] == role
    axes[1].scatter(df_filtered.loc[mask, 'pca_1'], df_filtered.loc[mask, 'pca_2'],
                   c=role_colors.get(role, 'gray'), label=role,
                   alpha=0.7, s=100, edgecolors='black', linewidth=1)

axes[1].set_xlabel('First Principal Component', fontsize=11)
axes[1].set_ylabel('Second Principal Component', fontsize=11)
axes[1].set_title('Player Roles', fontsize=13, fontweight='bold')
axes[1].legend(fontsize=9, loc='best')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/cluster_visualization.png', dpi=300, bbox_inches='tight')
print(" Cluster visualization saved to 'results/cluster_visualization.png'")
plt.close()

# Cluster analysis - average stats by cluster
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.ravel()

# Select key features for visualization
for i, feature in enumerate(features):
    cluster_stats[feature].plot(kind='bar', ax=axes[i], color='steelblue')
    axes[i].set_title(f'Average {feature} by Cluster', fontsize=12)
    axes[i].set_xlabel('Cluster', fontsize=10)
    axes[i].set_ylabel(feature, fontsize=10)
    axes[i].tick_params(axis='x', rotation=0)
    axes[i].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('results/cluster_analysis.png', dpi=300, bbox_inches='tight')
print(" Cluster analysis saved to 'results/cluster_analysis.png'")
plt.close()


fig, ax = plt.subplots(figsize=(12, 6))

role_stats = df_filtered.groupby('role')[features].mean()


role_stats_normalized = role_stats.copy()
for col in features:
    max_val = role_stats[col].max()
    if max_val > 0:
        role_stats_normalized[col] = role_stats[col] / max_val
    else:
        role_stats_normalized[col] = 0

role_stats_normalized.plot(kind='bar', ax=ax, colormap='Set3', width=0.8)
ax.set_title('Average Performance Metrics by Role (Normalized to Max)', fontsize=14, fontweight='bold')
ax.set_xlabel('Role', fontsize=12)
ax.set_ylabel('Normalized Value (Max = 1.0)', fontsize=12)
ax.legend(title='Metrics', fontsize=10, bbox_to_anchor=(1.05, 1), loc='upper left')
ax.tick_params(axis='x', rotation=45)
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(0, 1.1)

plt.tight_layout()
plt.savefig('results/role_comparison.png', dpi=300, bbox_inches='tight')
print(" Role comparison saved to 'results/role_comparison.png'")
plt.close()


fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.ravel()

for i, feature in enumerate(features):
    role_stats[feature].plot(kind='bar', ax=axes[i], color='steelblue', width=0.6)
    axes[i].set_title(f'Average {feature.capitalize()} by Role', fontsize=12, fontweight='bold')
    axes[i].set_xlabel('Role', fontsize=10)
    axes[i].set_ylabel(f'{feature.capitalize()}', fontsize=10)
    axes[i].tick_params(axis='x', rotation=45)
    axes[i].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('results/role_comparison_detailed.png', dpi=300, bbox_inches='tight')
print(" Detailed role comparison saved to 'results/role_comparison_detailed.png'")
plt.close()


print("\n STEP 9: Extracting Insights...")
print("-" * 60)

role_stats = df_filtered.groupby('role')[features].mean()

print("\n KEY INSIGHTS:")
print("=" * 60)

for role in role_stats.index:
    stats = role_stats.loc[role]
    count = (df_filtered['role'] == role).sum()
    print(f"\n{role}s ({count} players):")
    print(f"  • Average Goals: {stats['goals']:.2f}")
    print(f"  • Average Assists: {stats['assists']:.2f}")
    print(f"  • Average Passes: {stats['passes']:.2f}")
    print(f"  • Average Tackles: {stats['tackles']:.2f}")

print("\n" + "=" * 60)
print("\n APPLICATIONS:")
print("  ✓ Compare players objectively based on playing style")
print("  ✓ Build balanced squads with diverse role distribution")
print("  ✓ Identify players who might excel in different roles")
print("  ✓ Scout players based on team needs")
print("  ✓ Analyze team composition and balance")


print("\n STEP 10: Saving Results...")
print("-" * 60)

# Save to CSV
output_file = 'results/classified_players.csv'
df_filtered.to_csv(output_file, index=False)
print(f" Results saved to '{output_file}'")

# Display sample results
print("\n Sample Classified Players:")
print("=" * 60)
display_cols = ['player_name', 'goals', 'assists', 'passes', 'tackles', 'role']
print(df_filtered[display_cols].head(10).to_string(index=False))

print("\n" + "=" * 60)
print(" ANALYSIS COMPLETE!")
print("=" * 60)
print("\n Check the 'results' folder for:")
print("   • classified_players.csv - All players with roles")
print("   • elbow_method.png - Cluster selection graph")
print("   • cluster_analysis.png - Cluster characteristics")
print("   • cluster_visualization.png - 2D visualization")
print("   • role_comparison.png - Role comparison chart")
