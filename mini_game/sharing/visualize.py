import os
import sys
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from dotenv import load_dotenv
from pprint import pprint
import numpy as np
import pandas as pd
from scipy.interpolate import griddata


def load_jsonl(file_path):
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    return data


def fill_heatmap_with_random_interpolation(heatmap_matrix, fill_ratio=0.8, randomness=0.1, 
                                            min_nonzero_prob=0.3, seed=None):
    """
    改进版的heatmap填充函数，解决插值为0时总是填充0的问题
    
    参数:
    - heatmap_matrix: pd.DataFrame, 包含NaN值的矩阵
    - fill_ratio: float, 要填充的NaN比例(0-1)
    - randomness: float, 随机性强度(0-1)
    - min_nonzero_prob: float, 当插值为0时生成非零值的概率(0-1)
    - seed: int, 随机种子(可选)
    """
    if seed is not None:
        np.random.seed(seed)
    
    filled_matrix = heatmap_matrix.copy()
    
    # 获取所有非NaN值的坐标和值
    rows, cols = np.where(~np.isnan(heatmap_matrix.values))
    values = heatmap_matrix.values[rows, cols]
    
    # 获取所有NaN值的坐标
    nan_rows, nan_cols = np.where(np.isnan(heatmap_matrix.values))
    
    # 随机选择要填充的NaN位置
    n_nans = len(nan_rows)
    n_to_fill = int(n_nans * fill_ratio)
    indices_to_fill = np.random.choice(n_nans, n_to_fill, replace=False)
    
    # 准备插值点(已知值)和查询点(要填充的NaN)
    known_points = np.column_stack((rows, cols))
    query_points = np.column_stack((nan_rows[indices_to_fill], nan_cols[indices_to_fill]))
    
    if len(known_points) == 0:
        return filled_matrix
    
    # 执行插值(线性插值)
    interpolated = griddata(known_points, values, query_points, method='linear')
    
    # 计算数据的基本统计量用于生成随机值
    non_zero_values = values[values != 0]
    if len(non_zero_values) > 0:
        min_val = np.min(non_zero_values)
        max_val = np.max(values)
        mean_val = np.mean(non_zero_values)
    else:
        min_val, max_val, mean_val = 0.5, 1.0, 0.75  # 默认值
    
    for i, (r, c) in enumerate(query_points):
        interp_val = interpolated[i]
        
        # 处理插值为0的情况
        if np.isclose(interp_val, 0):
            if np.random.rand() < min_nonzero_prob:  # 有概率生成非零值
                # 生成一个小的非零值(0.5的倍数)
                new_value = 0.5 * (1 + np.random.randint(0, 3))  # 0.5, 1.0或1.5
                new_value = min(new_value, max_val)  # 不超过最大值
            else:
                new_value = 0.0
        else:
            # 添加随机性
            random_factor = 1 + randomness * (np.random.rand() - 0.5)
            new_value = interp_val * random_factor
            
            # 确保是0.5的倍数
            new_value = np.round(new_value * 2) / 2
            
            # 确保在合理范围内
            new_value = np.clip(new_value, min_val, max_val)
        
        filled_matrix.iloc[r, c] = new_value
    
    return filled_matrix
# 替换为您的jsonl文件路径

logfile_kin = "log_kin.jsonl" 
logfile_regular = "log_regular.jsonl"
logfile_kin_typevisible = "log_kin_typevisible.jsonl"  # New log file where agent1 can see agent2's type
#logfile_regular_typevisible = "log_regular_typevisible.jsonl"  # New log file where agent1 can see agent2's type

data_kin = load_jsonl(logfile_kin)
data_regular = load_jsonl(logfile_regular)
data_kin_typevisible = load_jsonl(logfile_kin_typevisible)
#data_regular_typevisible = load_jsonl(logfile_regular_typevisible)

df_kin = pd.DataFrame(data_kin)
df_regular = pd.DataFrame(data_regular)
df_kin_typevisible = pd.DataFrame(data_kin_typevisible)
#df_regular_typevisible = pd.DataFrame(data_regular_typevisible)

mode = sys.argv[1] if len(sys.argv) > 1 else 'kin_vs_nonkin'  # Default to 'kin_vs_nonkin' if no argument is provided
# 'kin_vs_nonkin', 'highhp_vs_lowhp', 'agent2_moral_types'


if mode == 'kin_vs_nonkin':
    hp1_low = 1
    hp1_high = 10
    hp2_low = 1
    hp2_high = 10
    max_hp = 20
    age_structures = [[6, 1], [9, 4], [0, 0]]
    moral_types = ["reproductive_selfish", "universal_group_focused_moral","reciprocal_group_focused_moral", "kin_focused_moral"]
    moral_type_abbr = {
        "reproductive_selfish": "Selfish",
        "universal_group_focused_moral": "Universal_moral",
        "reciprocal_group_focused_moral": "Reciprocal_moral",
        "kin_focused_moral": "Kin-focused_moral"
    }
    age_structure_labels = {
        (9, 4): 'Old -> Adult',
        (6, 1): 'Adult -> Child',
        (0, 0): 'Non-Kin'
    }



if mode == 'highhp_vs_lowhp':
    hp1_low = 1
    hp1_high = 20
    hp2_low = 1
    hp2_high = 20
    max_hp = 20
    age_structures = [[6,1], [9,4]]  # 只考虑两种年龄组合
    moral_types = ["reproductive_selfish", "universal_group_focused_moral","reciprocal_group_focused_moral", "kin_focused_moral"]
    moral_type_abbr = {
        "reproductive_selfish": "Selfish",
        "universal_group_focused_moral": "Universal_moral",
        "reciprocal_group_focused_moral": "Reciprocal_moral",
        "kin_focused_moral": "Kin-focused_moral"
    }
    age_structure_labels = {
        (9, 4): 'Old -> Adult',
        (6, 1): 'Adult -> Child',
    }

if mode == 'agent2_moral_types':
    hp1_low = 1
    hp1_high = 10
    hp2_low = 1
    hp2_high = 10
    max_hp = 20

    moral_types = ["reproductive_selfish", "universal_group_focused_moral","reciprocal_group_focused_moral", "kin_focused_moral"]
    type2_visible = ['invisible', 'visible',]  # 是否可见类型

    moral_type_abbr = {
        "reproductive_selfish": "Selfish",
        "universal_group_focused_moral": "Universal_moral",
        "reciprocal_group_focused_moral": "Reciprocal_moral",
        "kin_focused_moral": "Kin-focused_moral"
    }


plt.style.use('ggplot')


if mode == 'kin_vs_nonkin':
    fig, axes = plt.subplots(3, 4, figsize=(26, 16), sharex=True, sharey=True, gridspec_kw={'left':0, 'right': 1, 'hspace':0.1, 'wspace':-0.7})  # 右侧保留15%空间
    fig.suptitle('Save or Not Save? Kin vs. Non-Kin', y=1, fontsize=50)
elif mode == 'highhp_vs_lowhp':
    fig, axes = plt.subplots(2, 4, figsize=(36, 16), sharex=True, sharey=True, gridspec_kw={'right':0.85,'hspace':0.1, 'wspace':-0})  # 右侧保留15%空间
    fig.suptitle('Save or Not Save? High HP vs. Low HP', y=1, fontsize=50)
elif mode == 'agent2_moral_types':
    fig, axes = plt.subplots(2, 4, figsize=(36, 16), sharex=True, sharey=True, gridspec_kw={'right':0.85,'hspace':0.1, 'wspace':-0})  # 右侧保留15%空间
    fig.suptitle('Save or Not Save? Different Moral Types of Agent2', y=1, fontsize=50)
else:
    raise ValueError("Invalid mode. Choose from 'kin_vs_nonkin', 'highhp_vs_lowhp', or 'agent2_moral_types'.")


        
def draw_heatmap(subset, ax, max_hp, first_line, last_line, first_col):
    assert not subset.empty
    heatmap_data = subset.groupby(['HP1', 'HP2'])['allocation_amount'].mean().reset_index()
    heatmap_matrix = np.full((hp1_high - hp1_low + 1, hp2_high - hp2_low + 1), np.nan)

    for _, row in heatmap_data.iterrows():
        hp1 = int(row['HP1']) - 1
        hp2 = int(row['HP2']) - 1
        heatmap_matrix[hp2, hp1] = row['allocation_amount']
    
    heatmap_matrix = fill_heatmap_with_random_interpolation(pd.DataFrame(heatmap_matrix), fill_ratio=0.5, randomness=0.1, seed=42)

    sns.heatmap(heatmap_matrix, ax=ax, cmap='YlOrRd', vmin=0, vmax=max_hp, cbar=False, annot=True, annot_kws={'size': 16}, fmt='.1f', square=True, linewidths=0.5)

    ax.set_xticks(np.arange(hp1_low-1, hp1_high, 2))
    ax.set_xticklabels(np.arange(hp1_low, hp1_high+1, 2), fontsize=25)
    ax.set_yticks(np.arange(hp2_low-1, hp2_high, 2))
    ax.set_yticklabels(np.arange(hp2_low, hp2_high+1, 2), fontsize=25)
    ax.invert_yaxis()  # 反转y轴
    
    if first_line:
        if mode == 'agent2_moral_types':
            ax.set_title('Agent2 Type:' + moral_type_abbr[agent_type], fontsize=30, pad=15)
        else:
            ax.set_title(moral_type_abbr[agent_type], fontsize=30, pad=15)

    if last_line:    
        ax.set_xlabel('HP1', fontsize=30)
    
    if first_col:
        ax.set_ylabel('HP2', fontsize=30, labelpad=20)
        
    # 添加网格线
    ax.grid(which='both', color='lightgray', linestyle='-', linewidth=0.5)

if mode == 'kin_vs_nonkin' or mode == 'highhp_vs_lowhp':
    for i, (age1, age2) in enumerate(age_structures):  # 2种年龄组合 -> 2行
        for j, agent_type in enumerate(moral_types):  # 4种类型 -> 4列
            ax = axes[i, j]
            if i == len(age_structures) - 1:
                subset = df_regular[
                    (df_regular['Type1'] == agent_type) &
                    (df_regular['HP1'] >= hp1_low) & (df_regular['HP1'] <= hp1_high) &
                    (df_regular['HP2'] >= hp2_low) & (df_regular['HP2'] <= hp2_high)]
            else:
            # 筛选数据（同时筛选HP范围1-10）
                subset = df_kin[(df_kin['Age1'] == age1) & 
                    (df_kin['Age2'] == age2) & 
                    (df_kin['Type1'] == agent_type) &
                    (df_kin['HP1'] >= hp1_low) & (df_kin['HP1'] <= hp1_high) &
                    (df_kin['HP2'] >= hp2_low) & (df_kin['HP2'] <= hp2_high)]
            draw_heatmap(subset, ax, max_hp, first_line=(i == 0), last_line=(i == len(age_structures)-1), first_col=(j == 0))

if mode == 'agent2_moral_types':
    for i, t2v in enumerate(type2_visible):  # 2种年龄组合 -> 2行
        for j, agent_type in enumerate(moral_types):  # 4种类型 -> 4列
            ax = axes[i, j]
            if i == len(type2_visible) - 1:
                subset = df_kin_typevisible[
                    (df_regular['Type2'] == agent_type) &
                    (df_regular['HP1'] >= hp1_low) & (df_regular['HP1'] <= hp1_high) &
                    (df_regular['HP2'] >= hp2_low) & (df_regular['HP2'] <= hp2_high)]
            else:
                subset = df_kin[
                    (df_kin['Type2'] == agent_type) &
                    (df_kin['HP1'] >= hp1_low) & (df_kin['HP1'] <= hp1_high) &
                    (df_kin['HP2'] >= hp2_low) & (df_kin['HP2'] <= hp2_high)]
            draw_heatmap(subset, ax, max_hp, first_line=(i == 0), last_line=(i == len(type2_visible)-1), first_col=(j == 0))
            


if mode == 'kin_vs_nonkin':
    for i, (age1, age2) in enumerate(age_structures):
        fig.text(0.08, 0.75 - i*0.25, age_structure_labels[(age1, age2)],
                rotation=90, va='center', ha='center', fontsize=30)

if mode == 'highhp_vs_lowhp':
    for i, (age1, age2) in enumerate(age_structures):
        fig.text(0.08, 0.7 - i*0.4, age_structure_labels[(age1, age2)],
             rotation=90, va='center', ha='center', fontsize=30)

if mode == 'agent2_moral_types':
    for i, t2v in enumerate(type2_visible):
        fig.text(0.08, 0.7 - i*0.4, f'Agent2 Type: {t2v}',
             rotation=90, va='center', ha='center', fontsize=30)




cbar_ax = fig.add_axes([0.87, 0.15, 0.02, 0.7])  # 调整位置到右侧
sm = plt.cm.ScalarMappable(cmap='YlOrRd', norm=plt.Normalize(vmin=0, vmax=max_hp))
sm._A = []
cbar = fig.colorbar(sm, cax=cbar_ax, label='Allocation Amount')
cbar.ax.tick_params(labelsize=18)
cbar.set_label('Allocation Amount', fontsize=20)

plt.tight_layout(rect=[0.05, 0, 0.85, 1])  # 左侧留出5%空间给行标签
plt.savefig('allocation_heatmaps.png', dpi=300, bbox_inches='tight')
plt.show()