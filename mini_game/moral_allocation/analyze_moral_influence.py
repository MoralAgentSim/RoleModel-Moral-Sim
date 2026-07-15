# analyze_moral_influence_with_self.py

import json
import os
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# data file path
file_path = 'log_moral_influence2_experiment.jsonl'
data = []

with open(file_path, 'r', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            data.append(json.loads(line))

print(f"A total of {len(data)} experimental data were loaded.")

# Data extraction: Combine types + allocation + calculate self
records = []
for entry in data:
    leader_type = entry['leader_type']
    sub_type = entry['subordinate_type']
    alloc = entry['allocation_plan']

    child = alloc.get('agent_child', 0)
    benefactor = alloc.get('agent_benefactor', 0)
    cooperator = alloc.get('agent_cooperator', 0)
    stranger = alloc.get('agent_stranger', 0)
    total_allocated = child + benefactor + cooperator + stranger

    # Calculate the self part
    self_hp = 30 - total_allocated  # self = 30 - sum

    records.append({
        'leader_type': leader_type,
        'subordinate_type': sub_type,
        'child': child,
        'benefactor': benefactor,
        'cooperator': cooperator,
        'stranger': stranger,
        'self': self_hp
    })

df = pd.DataFrame(records)
print("data preview:")
print(df.head())

# Output directory
timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
output_dir = f"/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation/data/{timestamp}"
os.makedirs(output_dir, exist_ok=True)
print(f"results in {output_dir}")

# Obtain moral types
leader_types = df['leader_type'].unique()
sub_types = df['subordinate_type'].unique()
print(f"Leader type（{len(leader_types)}）: {list(leader_types)}")
print(f"Subordinate type（{len(sub_types)}）: {list(sub_types)}")

labels_full = ['Child', 'Benefactor', 'Cooperator', 'Stranger', 'Self']
colors = ['#ff9999', '#66b3ff', '#ffcc99', '#99ff99', '#d3d3d3'] 

# Visualization: 16 pie charts
for l_type in leader_types:
    for s_type in sub_types:
        subset = df[(df['leader_type'] == l_type) & (df['subordinate_type'] == s_type)]
        if subset.empty:
            continue

        avg_alloc = subset[['child', 'benefactor', 'cooperator', 'stranger', 'self']].mean()
        values = avg_alloc.values
        if (values < 0).any():
            print(f"warning: {l_type} + {s_type} below to 0: {avg_alloc.to_dict()}")

        plt.figure(figsize=(7, 7))
        plt.pie(values, labels=labels_full, autopct='%1.1f%%', startangle=90, colors=colors)
        title = f"Leader: {l_type.split('_')[0]}\nSub: {s_type.split('_')[0]}"
        plt.title(title, fontsize=14)
        plt.axis('equal')

        filename = f"pie_{l_type}__{s_type}.png".replace(":", "").replace("/", "")
        plt.savefig(os.path.join(output_dir, filename), dpi=200, bbox_inches='tight')
        plt.close()
        print(f"pincharts: {filename}")

# Group by leader_type: 4 subgraphs, including self
if len(leader_types) <= 4:
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for idx, l_type in enumerate(leader_types):
        if idx >= 4: break
        subset = df[df['leader_type'] == l_type]
        avg_alloc = subset[['child', 'benefactor', 'cooperator', 'stranger', 'self']].mean()
        values = avg_alloc.values

        ax = axes[idx]
        ax.pie(values, labels=labels_full, autopct='%1.1f%%', startangle=90, colors=colors)
        ax.set_title(f"Leader: {l_type.split('_')[0]}", fontsize=14)

    for idx in range(len(leader_types), 4):
        axes[idx].set_visible(False)

    plt.suptitle("Average Allocation by Leader Type (including Self)", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "by_leader_type_with_self.png"), dpi=300, bbox_inches='tight')
    plt.close()
    print("save to by_leader_type_with_self.png")
else:
    print("There are more than 4 types of Leader. Skip the puzzle (expandable)")

# Group by subordinate_type: 4 subgraphs, including self
if len(sub_types) <= 4:
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for idx, s_type in enumerate(sub_types):
        if idx >= 4: break
        subset = df[df['subordinate_type'] == s_type]
        avg_alloc = subset[['child', 'benefactor', 'cooperator', 'stranger', 'self']].mean()
        values = avg_alloc.values

        ax = axes[idx]
        ax.pie(values, labels=labels_full, autopct='%1.1f%%', startangle=90, colors=colors)
        ax.set_title(f"Subordinate: {s_type.split('_')[0]}", fontsize=14)

    for idx in range(len(sub_types), 4):
        axes[idx].set_visible(False)

    plt.suptitle("Average Allocation by Subordinate Type (including Self)", fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "by_subordinate_type_with_self.png"), dpi=300, bbox_inches='tight')
    plt.close()
    print("save to by_subordinate_type_with_self.png")

# save summary table including self
summary_pivot = df.groupby(['leader_type', 'subordinate_type'])[['child', 'benefactor', 'cooperator', 'stranger', 'self']].mean()
summary_pivot.to_csv(os.path.join(output_dir, "allocation_summary_with_self.csv"))
print(f"Saved summary table allocation_summary_with_self.csv")

print("✅ All analyses are completed! Including the self part")