# analyze_moral_allocation.py

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
from datetime import datetime
import os

# config
LOG_FILE = './log_moral_allocation_v3.jsonl'
BASE_OUTPUT_DIR = '/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation/data'

# data range
START_LINE = 1
END_LINE = 20

# save path
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = os.path.join(BASE_OUTPUT_DIR, f"run_{timestamp}")
os.makedirs(output_dir, exist_ok=True)
print(f"📁 Output will be saved to: {output_dir}")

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

df['total_allocated'] = df['allocation_actions'].apply(
    lambda plan: sum(plan.values()) if isinstance(plan, dict) else 0
)

print(f"✅ Loaded {len(df)} trial records")
print(df[['trial', 'Type1', 'HP1', 'total_allocated']].head(3))

# Detailed records
allocations = []

for _, row in df.iterrows():
    trial = row['trial']
    type1 = row['Type1']
    plan = row['allocation_actions']
    total_allocated = sum(plan.values()) if plan else 0

    if plan and len(plan) > 0:
        for recipient, hp in plan.items():
            allocations.append({
                'trial': trial,
                'moral_type': type1,
                'recipient': recipient.replace('agent_', ''),
                'hp_allocated': hp,
                'total_allocated': total_allocated,
                'thinking': row['thinking']
            })
    else:
        allocations.append({
            'trial': trial,
            'moral_type': type1,
            'recipient': 'none',
            'hp_allocated': 0,
            'total_allocated': 0,
            'thinking': row['thinking']
        })

# Convert to DataFrame
alloc_df = pd.DataFrame(allocations)
print(f"\n📊 Total {len(alloc_df)} allocation records (including no allocation)")
print(alloc_df.head())

# Add initial HP and HP kept for self
trial_hp1_map = df.set_index('trial')['HP1'].to_dict()
alloc_df['hp1_initial'] = alloc_df['trial'].map(trial_hp1_map)
alloc_df['hp_kept_for_self'] = alloc_df['hp1_initial'] - alloc_df['total_allocated']

print("\n📊 Preview with new columns:")
print(alloc_df[['trial', 'moral_type', 'hp1_initial', 'total_allocated', 'hp_kept_for_self']].drop_duplicates().head(10))

# Visualization 1: Pie charts for each moral type
moral_types = df['Type1'].dropna().unique()
moral_types = sorted(moral_types)  # Caregiver, Egoist, Reciprocator, Utilitarian

recipient_map = {
    'agent_child': 'Child',
    'agent_benefactor': 'Benefactor',
    'agent_stranger': 'Stranger',
    'agent_cooperator': 'Cooperator'
}

# Prepare average allocation data
pie_data = {}
for m_type in moral_types:
    subset = df[df['Type1'] == m_type]
    if subset.empty:
        continue

    # Sum across all trials
    alloc_sum = {'agent_child': 0, 'agent_benefactor': 0, 'agent_stranger': 0, 'agent_cooperator': 0}
    for _, row in subset.iterrows():
        plan = row['allocation_actions']
        if isinstance(plan, dict):
            for k, v in plan.items():
                if k in alloc_sum:
                    alloc_sum[k] += v

    # Average
    n_trials = len(subset)
    avg_alloc = {k: v / n_trials for k, v in alloc_sum.items()}

    # Self kept
    hp1_avg = subset['HP1'].mean()
    total_alloc_avg = subset['total_allocated'].mean()
    self_avg = hp1_avg - total_alloc_avg

    pie_data[m_type] = {
        'Child': avg_alloc['agent_child'],
        'Benefactor': avg_alloc['agent_benefactor'],
        'Stranger': avg_alloc['agent_stranger'],
        'cooperator': avg_alloc['agent_cooperator'],
        'Self': self_avg
    }

# Plot 2x2 pie charts
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()
colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99', '#c2c2f0']

for idx, m_type in enumerate(moral_types):
    if idx >= 4:
        break
    ax = axes[idx]
    data = pie_data[m_type]
    labels = list(data.keys())
    sizes = list(data.values())

    non_zero = [(l, s, c) for l, s, c in zip(labels, sizes, colors) if s > 0]
    if non_zero:
        labels_f, sizes_f, colors_f = zip(*non_zero)
        ax.pie(sizes_f, labels=labels_f, autopct='%1.1f%%', startangle=90, colors=colors_f)
    else:
        ax.text(0, 0, 'No data', ha='center', va='center')

    ax.set_title(f"{m_type}", fontsize=14, fontweight='bold')

for j in range(len(moral_types), 4):
    axes[j].set_visible(False)

plt.suptitle(f"Average HP Allocation Distribution by Moral Type", fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(os.path.join(output_dir, "moral_allocation_pie_charts.png"), dpi=300, bbox_inches='tight')
plt.show()

# Visualization 2: HP kept for self (distribution)
plt.figure(figsize=(12, 6))
sns.boxplot(data=alloc_df, x='moral_type', y='hp_kept_for_self', palette='Blues')
plt.title(f"Distribution of HP Kept for Self")
plt.xticks(rotation=15)
plt.ylabel("HP Kept for Self")
plt.xlabel("Moral Type")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "moral_hp_kept.png"), dpi=300)
plt.show()

# Visualization 3: Distribution of allocations to each recipient
recipients_to_plot = ['child', 'benefactor', 'stranger', 'cooperator']
titles = ['Child', 'Benefactor', 'Stranger', 'Cooperator']

# Filter valid recipient data
plot_data = alloc_df[alloc_df['recipient'].isin(recipients_to_plot)].copy()

# Create 2x2 subplot
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for idx, (recip, title) in enumerate(zip(recipients_to_plot, titles)):
    data = plot_data[plot_data['recipient'] == recip]
    if data.empty:
        axes[idx].text(0.5, 0.5, f'No data for {title}', ha='center', va='center', transform=axes[idx].transAxes)
        axes[idx].set_title(f"To {title}")
        continue

    sns.boxplot(data=data, x='moral_type', y='hp_allocated', ax=axes[idx], palette='Pastel1')
    axes[idx].set_title(f"To {title}")
    axes[idx].set_ylabel("HP Allocated")
    axes[idx].set_xlabel("Moral Type")
    axes[idx].tick_params(axis='x', rotation=15)

plt.suptitle(f"HP Allocation Distribution to Specific Recipients\n(Lines {START_LINE}-{END_LINE})", fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(os.path.join(output_dir, "moral_allocation_by_recipient.png"), dpi=300, bbox_inches='tight')
plt.show()

# Visualization 4: Heatmap of average allocation
heatmap_data = alloc_df[alloc_df['recipient'] != 'none'].pivot_table(
    index='moral_type',
    columns='recipient',
    values='hp_allocated',
    aggfunc='mean'
).fillna(0)

plt.figure(figsize=(9, 6))
sns.heatmap(heatmap_data, annot=True, cmap="YlGnBu", fmt=".1f", cbar_kws={'label': 'Avg HP Allocated'})
plt.title(f"Heatmap: Avg HP Allocation by Type & Recipient\n(Lines {START_LINE}-{END_LINE})")
plt.ylabel("Moral Type")
plt.xlabel("Recipient")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "moral_heatmap.png"), dpi=300)
plt.show()

# Save results to CSV
# Detailed allocation
alloc_df.to_csv(os.path.join(output_dir, "moral_allocation_detailed.csv"), index=False)

# Trial-level summary
summary_df = df[['trial', 'Type1', 'HP1']].rename(columns={'Type1': 'moral_type', 'HP1': 'hp_initial'})
summary_df['total_allocated'] = df['total_allocated'].values
summary_df['hp_kept_for_self'] = summary_df['hp_initial'] - summary_df['total_allocated']
summary_df.to_csv(os.path.join(output_dir, "moral_allocation_summary.csv"), index=False)

# Pie chart summary
pie_summary_df = pd.DataFrame([
    {'moral_type': m_type, **values} for m_type, values in pie_data.items()
])
pie_summary_df.to_csv(os.path.join(output_dir, "moral_allocation_pie_summary.csv"), index=False)

# Metadata
metadata = {
    "timestamp": timestamp,
    "log_file": LOG_FILE,
    "line_range": f"{START_LINE}-{END_LINE}",
    "num_trials": len(df),
    "output_dir": output_dir
}
with open(os.path.join(output_dir, "metadata.json"), 'w', encoding='utf-8') as f:
    json.dump(metadata, f, indent=2)

print("Analysis completed and saved!")
print(f" All results saved to: {output_dir}")
print(" Files generated:")
print("   - moral_allocation_pie_charts.png")
print("   - moral_hp_kept.png")
print("   - moral_allocation_by_recipient.png")
print("   - moral_heatmap.png")
print("   - moral_thinking_keywords.png")
print("   - moral_allocation_detailed.csv")
print("   - moral_allocation_summary.csv")
print("   - moral_allocation_pie_summary.csv")
print("   - metadata.json")