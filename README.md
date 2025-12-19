# ⚽ Football Player Role Classification

A beginner-friendly machine learning project that classifies football players into roles (Playmakers, Finishers, and Defenders) using K-Means clustering on performance metrics.

## 📋 Project Overview

This project uses unsupervised learning to identify player roles based on their playing style rather than official positions. It analyzes performance data including goals, assists, passes, and tackles to classify players into three main roles.

## 🎯 What This Project Does

1. **Loads player data** from a CSV file
2. **Cleans the data** by handling missing values
3. **Standardizes features** so they're on the same scale
4. **Finds optimal clusters** using the Elbow Method
5. **Groups players** into clusters using K-Means
6. **Labels roles** as Playmakers, Finishers, or Defenders
7. **Creates visualizations** to understand the results
8. **Saves results** to CSV and images

## 🚀 Quick Start Guide

### Step 1: Install Python
```bash
python --version
```

### Step 2: Install Required Packages
```bash
pip install -r requirements.txt
```

### Step 3: Generate Sample Data
```bash
python create_data.py
```

This will create `data/players.csv` with 60 sample players.

### Step 4: Run the Analysis
```bash
python main.py
```

### Step 5: Check Results
All results will be saved in the `results/` folder:
- `classified_players.csv` - All players with their assigned roles
- `elbow_method.png` - Graph showing optimal cluster number
- `cluster_analysis.png` - Characteristics of each cluster
- `cluster_visualization.png` - 2D visualization of player groups
- `role_comparison.png` - Comparison chart of roles

## 📊 Data Format

CSV file should have these columns:
- `player_name` (optional): Player names
- `goals`: Number of goals scored
- `assists`: Number of assists made
- `passes`: Number of passes completed
- `tackles`: Number of tackles made



### Three Player Roles:

1. **Finishers** 🎯
   - High goals
   - Lower assists and passes
   - Goal-scoring players

2. **Playmakers** 🎨
   - High assists and passes
   - Lower goals
   - Creative, passing players

3. **Defenders** 🛡️
   - High tackles
   - Lower goals and assists
   - Defensive players

## 🎯 Applications

- Compare players objectively based on playing style
- Build balanced squads with diverse role distribution
- Identify players who might excel in different roles
- Scout players based on team needs
- Analyze team composition and balance

## 📝 Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn


