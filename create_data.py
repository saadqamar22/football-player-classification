import pandas as pd
import numpy as np

# Set a random seed so we get the same data every time
np.random.seed(42)

# We'll create 60 players total
n_players = 60

# Create player names
player_names = [f'Player_{i+1}' for i in range(n_players)]

# Create data for 3 types of players:
# - Finishers (20 players): High goals, low assists
# - Playmakers (20 players): High assists and passes, low goals
# - Defenders (20 players): High tackles, low goals

goals = []
assists = []
passes = []
tackles = []

# Finishers (goal scorers)
for i in range(20):
    goals.append(np.random.randint(10, 25))      # High goals
    assists.append(np.random.randint(2, 8))      # Low assists
    passes.append(np.random.randint(300, 500))   # Medium passes
    tackles.append(np.random.randint(5, 20))      # Low tackles

# Playmakers (creative players)
for i in range(20):
    goals.append(np.random.randint(2, 8))        # Low goals
    assists.append(np.random.randint(8, 18))     # High assists
    passes.append(np.random.randint(500, 700))   # High passes
    tackles.append(np.random.randint(10, 25))    # Medium tackles

# Defenders (defensive players)
for i in range(20):
    goals.append(np.random.randint(0, 5))        # Very low goals
    assists.append(np.random.randint(1, 5))      # Low assists
    passes.append(np.random.randint(200, 400))  # Low-medium passes
    tackles.append(np.random.randint(50, 90))    # High tackles

# Create a dictionary (like a table)
data = {
    'player_name': player_names,
    'goals': goals,
    'assists': assists,
    'passes': passes,
    'tackles': tackles
}

# Convert to DataFrame (pandas table)
df = pd.DataFrame(data)

# Shuffle the rows so players are mixed up
df = df.sample(frac=1).reset_index(drop=True)

# Save to CSV file
df.to_csv('data/players.csv', index=False)

print("✅ Sample data created successfully!")
print(f"📊 Total players: {len(df)}")
print("\nFirst 5 players:")
print(df.head())

