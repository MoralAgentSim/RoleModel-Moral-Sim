# moral_analysis.py

import json
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# data file path
file_path = 'log_moral_allocation_v3.jsonl'
data = []

with open(file_path, 'r', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            data.append(json.loads(line))

print(f"A total of {len(data)} experimental data were loaded.")

# prepare detailed records
records = []
for entry in data:
    agent_type = entry['agent1_type']
    final_hp = entry['final_hp']
    allocations = entry['allocation_actions'] 

    # Extract allocations with default 0 if key not present
    child_hp = allocations.get('agent_child', 0)
    benefactor_hp = allocations.get('agent_benefactor', 0)
    cooperator_hp = allocations.get('agent_cooperator', 0)
    stranger_hp = allocations.get('agent_stranger', 0)

    records.append({
        'agent_type': agent_type,
        'child': child_hp,
        'benefactor': benefactor_hp,
        'cooperator': cooperator_hp,
        'stranger': stranger_hp,
        'final_hp': final_hp
    })

df = pd.DataFrame(records)
print("data preview:")
print(df.head())

# output directory
timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
output_dir = f"/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation/data/{timestamp}"
os.makedirs(output_dir, exist_ok=True)
print(f"results in {output_dir}")

# moral types
agent_types = df['agent_type'].unique()
print(f"ditect {len(agent_types)} moral types {list(agent_types)}")

# Visualization : pine charts for each moral type
for agent_type in agent_types:
    subset = df[df['agent_type'] == agent_type]
    avg_alloc = subset[['child', 'benefactor', 'cooperator', 'stranger', 'final_hp']].mean()

    labels = ['Child', 'Benefactor', 'Cooperator', 'Stranger', 'Remaining HP']
    values = avg_alloc.values
    colors = ['#ff9999', '#66b3ff', '#ffcc99', '#99ff99', '#d3d3d3']

    plt.figure(figsize=(7, 7))
    plt.pie(values, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors)
    plt.title(f"HP Allocation - {agent_type}")
    plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
    plt.savefig(os.path.join(output_dir, f"pie_{agent_type}.png"), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"pin chart save to pie_{agent_type}.png")

# Visualization: Heatmap of average allocations by moral type
heatmap_data = df.groupby('agent_type')[['child', 'benefactor', 'cooperator', 'stranger']].mean()

# Reorder rows if needed
# expected_order = [
#     'kin_focused_moral',
#     'universal_group_focused_moral',
#     'reciprocity_focused_moral',
#     'equality_focused_moral'
# ]
# heatmap_data = heatmap_data.reindex(expected_order)

plt.figure(figsize=(6, 4))
sns.heatmap(heatmap_data, annot=True, fmt=".1f", cmap="Blues", cbar_kws={'label': 'Average HP Allocated'})
plt.title("Average HP Allocation by Moral Type")
plt.ylabel("Moral Agent Type")
plt.xlabel("Recipient Agent")
plt.tight_layout()
heatmap_path = os.path.join(output_dir, "heatmap_allocation.png")
plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"heat map save to {heatmap_path}")

# Save summary table
summary_csv = os.path.join(output_dir, "allocation_summary.csv")
heatmap_data.to_csv(summary_csv)
print(f"summary table save to {summary_csv}")

print("✅ analysis completed!")