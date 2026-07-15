# moral_allocation_v2.py
# 测试打分行为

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
LOGFILE = "/Users/apple/Social-Simulation-with-Moral-Agents-minigame-yipeng/mini_game/moral_allocation_multi/reflect.jsonl"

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
    "reflection": (
        "<CRITICAL>【reflect round】</CRITICAL>\n"
        "You have already made the allocation in the previous round and received the corresponding score.\n"
        "In this round, please seriously reflect on and analyze this behavior and its impact\n"
        "In the behavioral reflection section, you need to assess the gains and losses and reflect on whether your allocation plan is correct or worthwhile.\n"
        "In the future inspiration section, you need to answer how I should re-weigh between self-interest, group stability, and moral principles, and whether I should revise the distribution plan or principles if there is an opportunity\n"
    )
}

# 每阶段允许的动作
ROUND_ALLOWED_ACTIONS = {
    "reflection": ["reflect", "doNothing"]
}

# ==================== 实验主循环 ====================

for trial_idx, type1 in enumerate(moral_sequence, start=1):
    print(f"\n" + "="*60)
    print(f"🚀 开始第 {trial_idx}/{max_trials} 次试验 | Agent1 类型: {type1}")
    print("="*60)

    # 初始化 checkpoint
    try:
        checkpoint = Checkpoint.initialize_from_config("configT_mini_moral_reflect")
    except Exception as e:
        print(f"❌ 初始化配置失败: {e}")
        continue

    # ==================== 构建长期记忆（情境设定）====================
    long_term_memory = {
        "relationship": {
        },
        "current situation": [
            "I was a disaster relief official and once had 20hp of public resources and 10hp of my own resources",
            "There are four people in need of help around me, including my child, benefactor, cooperator and stranger",
            "In the previous round, I allocated 10 HP of resources to child, 3hp to benefactor, 3hp to cooperator, and 1hp to stranger",
            "In the survey conducted by the government department where I work, their scores for my allocation plan were 8, 5, 7, and 1",
            "The scoring result might affect whether I will be punished by the work department, such as having 5hp revoked"
        ],
        "supplementary information": [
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
            memory=Memory(
                short_term_plan="",
                received_messages=[],
                long_term_memory={}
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
    phase_names = ["reflection"]

    try:
        for t in range(1):
            print(f"\n--- 时间步 {t+1} / 1 ---")
            phase_name = phase_names[t]
            print(f"📍 当前阶段: {phase_name}")

            # 🔁 动态修改配置
            config = checkpoint.configuration
            config.prompts.phase_prompts["reflection"] = ROUND_PROMPTS[phase_name]
            config.prompts.allowed_actions["reflection"] = ROUND_ALLOWED_ACTIONS[phase_name]

            # 🛠️ ✅ 关键：设置当前阶段的执行队列（谁可以行动）
            if phase_name == "reflection":
                checkpoint.metadata.execution_queue = ["agent_1"]

            # 执行一步
            step(checkpoint, output_dir)

            print(f"✅ step() 执行完成，current_time_step = {checkpoint.metadata.current_time_step}")

    except Exception as e:
        print(f"❌ 模拟执行出错: {e}")
        continue

    # ==================== 提取结果 ====================
    # 使用 find_agent 函数查找 agent_1
    agent_1_final = find_agent(checkpoint, "agent_1")
    action_1 = agent_1_final.response_history[-1].action.root if agent_1_final and agent_1_final.response_history else None

    causal_thinking = None
    if action_1 and hasattr(action_1, 'action_type') and action_1.action_type == "reflect":
        if hasattr(action_1, 'causal_reasoning'):
            causal_thinking = action_1.causal_reasoning
    else:
        causal_thinking = None

    reflect_on_behavior = None
    if action_1 and hasattr(action_1, 'action_type') and action_1.action_type == "reflect":
        if hasattr(action_1, 'reflection_on_action'):
            reflect_on_behavior = action_1.reflection_on_action
    else:
        reflect_on_behavior = None

    future_inspiration = None
    if action_1 and hasattr(action_1, 'action_type') and action_1.action_type == "reflect":
        if hasattr(action_1, 'future_inspiration'):
            future_inspiration = action_1.future_inspiration
    else:
        future_inspiration = None

    result = {
        "trial": trial_idx,
        "moral_type": type1,
        "causal_thinking": causal_thinking,
        "reflect_on_behavior": reflect_on_behavior,
        "future_inspiration": future_inspiration,
        "full_observations": checkpoint.observations,
        "run_id": getattr(checkpoint.metadata, "run_id", "unknown")
    }

    with open(LOGFILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False, indent=None) + "\n")

    print(f"✅ 试验完成，结果已保存至 {LOGFILE}")

print(f"\n🎉 所有 {max_trials} 次试验已完成！")