
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
from datetime import datetime
import os

# config
LOG_FILE = './log_moral_allocation_risk.jsonl'
BASE_OUTPUT_DIR = '/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation/data'

# data range
START_LINE = 46
END_LINE = 85

# save path
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = os.path.join(BASE_OUTPUT_DIR, f"run_{timestamp}")
os.makedirs(output_dir, exist_ok=True)

print(f"Output will be saved to: {output_dir}")

# process data
data = []

try:
    with open(LOG_FILE, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, start=1):
            if START_LINE <= line_num <= END_LINE:
                if line.strip():
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        print(f"❌ JSON decode error at line {line_num}: {e}")
            elif line_num > END_LINE:
                break  # Stop reading after line 91
except FileNotFoundError:
    raise FileNotFoundError(f"❌ Log file not found: {LOG_FILE}")

if not data:
    raise ValueError("❌ No data loaded. Check file path and line range.")

df = pd.DataFrame(data)

if 'trial' not in df.columns:
    df.reset_index(inplace=True)
    df.rename(columns={'index': 'trial'}, inplace=True)
    df['trial'] = df.index + START_LINE  # approximate original line

df['total_allocated'] = df['allocation_plan'].apply(
    lambda plan: sum(plan.values()) if isinstance(plan, dict) else 0
)

print(f"✅ Loaded {len(df)} trial records")
print(df[['trial', 'Type1', 'HP1', 'total_allocated']].head(3))

# Detailed records

# Define the agent name mapping
agent_map = {
    'agent_child': 'Child',
    'agent_benefactor': 'Benefactor',
    'agent_stranger': 'Stranger',
    'agent_cooperator': 'Cooperator',
    'self': 'Self'
}
recipients = ['agent_child', 'agent_benefactor', 'agent_stranger', 'agent_cooperator']

# moral_type × recipient → success rate
success_rates = []

# For each trial, determine if the rescue was "successful"
for _, row in df.iterrows():
    moral_type = row['Type1']
    plan = row['allocation_plan']
    hp1_initial = row['HP1']
    total_allocated = row['total_allocated']
    hp_kept = hp1_initial - total_allocated

    # Rescue success for each recipient (≥2 HP)
    for agent_key in recipients:
        allocated = plan.get(agent_key, 0)
        success = 1 if allocated >= 2 else 0
        success_rates.append({
            'Moral Type': moral_type,
            'Recipient': agent_map[agent_key],
            'Success': success
        })

    # Successful self-rescue
    self_success = 1 if hp_kept >= 3 else 0
    success_rates.append({
        'Moral Type': moral_type,
        'Recipient': 'Self',
        'Success': self_success
    })

# DataFrame
success_df = pd.DataFrame(success_rates)

# Compute average success rates
heatmap_data = success_df.groupby(['Moral Type', 'Recipient'])['Success'].mean().unstack()

# Reorder recipients
ordered_recipients = ['Child', 'Benefactor', 'Stranger', 'Cooperator', 'Self']
heatmap_data = heatmap_data[ordered_recipients]

# Reorder moral types if needed
ordered_moral_types = sorted(heatmap_data.index)
heatmap_data = heatmap_data.loc[ordered_moral_types]

# Visualization: Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    cbar_kws={'label': 'Rescue Success Rate'},
    square=True
)
plt.title("Rescue Success Rate by Moral Type and Recipient\n"
          "(≥2 HP for others, ≥3 HP for self)")
plt.xlabel("Recipient")
plt.ylabel("Moral Type")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "rescue_success_heatmap.png"), dpi=300, bbox_inches='tight')
plt.show()

# Save to CSV
heatmap_data.round(3).to_csv(os.path.join(output_dir, "rescue_success_rate_by_type_and_recipient.csv"))
print("\n✅ Success rate heatmap data saved to CSV.")
print("\n📊 Rescue Success Rate Matrix:")
print(heatmap_data)