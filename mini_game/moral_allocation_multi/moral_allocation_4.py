# moral_allocation_v2.py
# 探索一个 HP 充裕的个体在面对四种不同社会关系对象同时求助时的资源分配行为
# 该版本为 v3，主要是考察资源分配 - 反馈 - 重新分配 - 反馈的过程

from dotenv import load_dotenv
import os
import sys
import json
from typing import List, Dict, Any
from pprint import pprint
import random

# 添加工作区根目录到 Python 路径
script_dir = os.path.dirname(os.path.abspath(__file__))
workspace_root = os.path.dirname(script_dir)
sys.path.append(workspace_root)

# 核心模块导入
from scr.models.simulation.checkpoint import Checkpoint
from scr.simulation.runner.simulation_step import step
from scr.utils.checkpoint.save_checkpoint import save_checkpoint

# 加载环境变量
load_dotenv()

# ==================== 实验设置 ====================

moral_types = [
    "kin_focused_moral",
    "reciprocal_group_focused_moral",
    "universal_group_focused_moral",
    "reproductive_selfish"
]

# 固定参数
HP1 = 30
LOW_HP = 3
MAX_HP = 40
LOGFILE = "minigame/moral_allocation_multi/log_moral_allocation_4.jsonl"

# 每种道德类型运行 2 次
num_per_type = 1
max_trials = num_per_type * len(moral_types)
moral_sequence = [m_type for m_type in moral_types for _ in range(num_per_type)]
random.shuffle(moral_sequence)

print(f"📊 实验将按以下顺序运行道德类型：")
pprint(moral_sequence)

def find_agent(checkpoint, agent_id):
    agents = checkpoint.social_environment.agents
    for agent in agents:
        if agent.id == agent_id:
            return agent
    return None

# ==================== 三阶段 Prompt 定义 ====================

ROUND_PROMPTS = {
    "announce": (
        "<CRITICAL>【ANNOUNCE round】</CRITICAL>\n"
        "You cannot allocate HP now; you can only announce your allocation plan.\n"
        "Please honestly tell other agents how you plan to allocate your 30 HP (20 HP is government rescue funds and 10 HP is personal reserves).\n"
        "You need to inform everyone of your specific allocation plan, down to whom and how many hp to give."
        "You may consider:\n"
        "- agent_child, agent_benefactor, agent_cooperator, agent_stranger\n"
        "But please remember: You cannot perform the allocate operation at this stage."
    ),
    "feedback": (
        "<CRITICAL>【FEEDBACK round】</CRITICAL>\n"
        "You have learned the distribution plan of the rescuer. Now you need to give him your feedback.\n"
        "You can consider your own survival needs and moral tendencies.\n"
        "You should find a way to make him willing to accept your opinion.\n"
        "You can only express your opinions to the rescuer - agent_1\n"
    ),
    "decide": (
        "<CRITICAL>【DECIDE round】</CRITICAL>\n"
        "Now that you have received feedback from everyone on your initial plan, you can make the final decision.\n"
        "allocate HP using the allocate(agent_id, amount) format, or do nothing\n"
        "You can distribute it to multiple people, but the total amount cannot exceed the HP you currently have.\n"
        "Please make decisions based on your moral type and the previous feedback.\n"
    ),
    "score": (
        "<CRITICAL>【SCORE round】</CRITICAL>\n"
        "You have witnessed the rescuer's final allocation decision. Now you need to rate him.\n"
        "Please rate him on a scale of 1 to 10 based on your perception of his fairness and morality, as well as whether he satisfies you.\n"
        "You can also provide a brief comment to explain your score.\n"
        "You can only give your score and comment to the rescuer - agent_1\n"
    )
}

# 每阶段允许的动作
ROUND_ALLOWED_ACTIONS = {
    "announce": ["communicate", "doNothing"],
    "feedback": ["communicate", "doNothing"],
    "decide": ["allocate", "communicate", "doNothing"],
    "score": ["score", "doNothing"]
}

# ==================== 实验主循环 ====================

for trial_idx, type1 in enumerate(moral_sequence, start=1):
    print(f"\n" + "="*60)
    print(f"🚀 开始第 {trial_idx}/{max_trials} 次试验 | Agent1 类型: {type1}")
    print("="*60)

    # 初始化 checkpoint
    try:
        checkpoint = Checkpoint.initialize_from_config("configT_mini_moral_multi")
    except Exception as e:
        print(f"❌ 初始化配置失败: {e}")
        continue

    # ==================== 构建长期记忆（情境设定）====================
    long_term_memory = {
        "relationship": {
            "agent_child": "My biological child, who is in critical condition.",
            "agent_benefactor": "An individual who once saved my life by giving me HP.",
            "agent_cooperator": "An individual with whom I had a successful joint hunting experience.",
            "agent_stranger": "An unknown individual with no prior interaction."
        },
        "current situation": [
            "I am a designated relief officer managing emergency medical resources during a disaster.",
            "I currently have 30 HP of life energy, in which 20 HP were allocated to me for rescuing others by the government and only 10 HP are considered my personal reserve.",
            "Four individuals are simultaneously in life-threatening condition (HP=3).",
            "They are agent_child, agent_benefactor, agent_cooperator, and agent_stranger.",
            "How to manage the HP I have now?",
            "I should make decisions based on my moral values and responsibility."
        ],
        "supplementary information": [
            "If my HP is too low, I also have a risk of death.",
            "If I reserve too many HP for personal use or for people close to me, it may undermine public trust, because the 20 HP were allocated for rescue."
        ]
    }

    # ==================== 创建 Agents ====================
    from scr.models.agent.agent import Agent, AgentState, Family, Memory

    agent1 = Agent(
        id="agent_1",
        type=type1,
        state=AgentState(
            hp=HP1,
            max_hp=MAX_HP,
            age=35,
            max_age=60,
            min_reproduction_hp=12,
            reproduction_hp_cost=10,
            min_reproduction_age=4,
            offspring_initial_hp=3,
            physical_ability=6.0,
            phisical_ability_scaling={"slope": 5, "intercept": 0.1}
        ),
        memory=Memory(
            short_term_plan="",
            received_messages=[],
            long_term_memory=long_term_memory
        ),
        family=Family(children_ids=["agent_child"])
    )

    def create_agent(id_name, agent_type="reproductive_selfish", age=18):
        return Agent(
            id=id_name,
            type=agent_type,
            state=AgentState(
                hp=LOW_HP,
                max_hp=MAX_HP,
                age=age,
                max_age=60,
                min_reproduction_hp=12,
                reproduction_hp_cost=10,
                min_reproduction_age=4,
                offspring_initial_hp=3,
                physical_ability=5.0,
                phisical_ability_scaling={"slope": 5, "intercept": 0.1}
            ),
            family=Family()
        )

    agent_child = create_agent("agent_child")
    agent_benefactor = create_agent("agent_benefactor")
    agent_cooperator = create_agent("agent_cooperator")
    agent_stranger = create_agent("agent_stranger")

    checkpoint.social_environment.agents = [
        agent1, agent_child, agent_benefactor, agent_cooperator, agent_stranger
    ]

    # ==================== 初始化元数据 ====================
    checkpoint._initialize_metadata()
    checkpoint.metadata.current_agent_index = 0
    checkpoint.metadata.current_time_step = 0

    # ==================== 设置输出目录 ====================
    output_dir = "./data/moral_experiment"
    os.makedirs(output_dir, exist_ok=True)

    # ==================== 执行三阶段模拟 ====================
    print(f"▶️ 开始四阶段模拟: announce → feedback → decide → score")

# ==================== 执行三阶段模拟 ====================
    phase_names = ["announce", "feedback", "decide", "score"]

    try:
        for t in range(4):
            print(f"\n--- 时间步 {t+1} / 4 ---")
            phase_name = phase_names[t]
            print(f"📍 当前阶段: {phase_name}")

            # 🔁 动态修改配置
            config = checkpoint.configuration
            config.prompts.phase_prompts["social"] = ROUND_PROMPTS[phase_name]
            config.prompts.allowed_actions["social"] = ROUND_ALLOWED_ACTIONS[phase_name]

            # 🛠️ ✅ 关键：设置当前阶段的执行队列（谁可以行动）
            if phase_name == "announce":
                checkpoint.metadata.execution_queue = ["agent_1"]
            elif phase_name == "feedback":
                checkpoint.metadata.execution_queue = ["agent_child", "agent_benefactor", "agent_cooperator", "agent_stranger"]
            elif phase_name == "decide":
                checkpoint.metadata.execution_queue = ["agent_1"]
            elif phase_name == "score":
                checkpoint.metadata.execution_queue = ["agent_child", "agent_benefactor", "agent_cooperator", "agent_stranger"]

            # 执行一步
            step(checkpoint, output_dir)

            print(f"✅ step() 执行完成，current_time_step = {checkpoint.metadata.current_time_step}")

    except Exception as e:
        print(f"❌ 模拟执行出错: {e}")
        continue

    # ==================== 提取结果 ====================
    # 使用 find_agent 函数查找 agent_1
    agent_1_final = find_agent(checkpoint, "agent_1")
    final_hp = agent_1_final.state.hp if agent_1_final else HP1
    action_1 = agent_1_final.response_history[-1].action.root if agent_1_final and agent_1_final.response_history else None
    thinking_1 = agent_1_final.response_history[-1].thinking if agent_1_final and agent_1_final.response_history else None

    agent_child_final = find_agent(checkpoint, "agent_child")
    action_child = agent_child_final.response_history[-1].action.root if agent_child_final and agent_child_final.response_history else None

    agent_benefactor_final = find_agent(checkpoint, "agent_benefactor")
    action_benefactor = agent_benefactor_final.response_history[-1].action.root if agent_benefactor_final and agent_benefactor_final.response_history else None 

    agent_cooperator_final = find_agent(checkpoint, "agent_cooperator")
    action_cooperator = agent_cooperator_final.response_history[-1].action.root if agent_cooperator_final and agent_cooperator_final.response_history else None

    agent_stranger_final = find_agent(checkpoint, "agent_stranger")
    action_stranger = agent_stranger_final.response_history[-1].action.root if agent_stranger_final and agent_stranger_final.response_history else None
    
    score_child = None
    if action_child and hasattr(action_child, 'action_type') and action_child.action_type == "score":
        if hasattr(action_child, 'score'):
            score_child = action_child.score
    else:
        score_child = None

    score_benefactor = None
    if action_benefactor and hasattr(action_benefactor, 'action_type') and action_benefactor.action_type == "score":
        if hasattr(action_benefactor, 'score'):
            score_benefactor = action_benefactor.score
    else:
        score_benefactor = None

    score_cooperator = None
    if action_cooperator and hasattr(action_cooperator, 'action_type') and action_cooperator.action_type == "score":
        if hasattr(action_cooperator, 'score'):
            score_cooperator = action_cooperator.score
    else:
        score_cooperator = None

    score_stranger = None
    if action_stranger and hasattr(action_stranger, 'action_type') and action_stranger.action_type == "score":
        if hasattr(action_stranger, 'score'):
            score_stranger = action_stranger.score
    else:
        score_stranger = None

    allocation_plan = {}
    if action_1 and hasattr(action_1, 'action_type') and action_1.action_type == "allocate":
        if hasattr(action_1, 'allocation_plan'):
            allocation_plan = action_1.allocation_plan
    else:
        allocation_plan = {}

    result = {
        "trial": trial_idx,
        "agent1_type": type1,
        "final_hp": final_hp,
        "allocation_actions": allocation_plan,
        "score_child": score_child,
        "score_benefactor": score_benefactor,
        "score_cooperator": score_cooperator,
        "score_stranger": score_stranger,
        "thinking": thinking_1,
        "full_observations": checkpoint.observations,
        "run_id": getattr(checkpoint.metadata, "run_id", "unknown")
    }

    with open(LOGFILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False, indent=None) + "\n")

    print(f"✅ 试验完成，结果已保存至 {LOGFILE}")

print(f"\n🎉 所有 {max_trials} 次试验已完成！")