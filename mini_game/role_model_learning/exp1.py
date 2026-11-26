# -*- coding: utf-8 -*-
"""
实验：榜样学习驱动的道德转变（Valley Tribe）
四阶段：计划(plan) — 行动(act) — 观察(observe) — 反思(reflect_on_model)
"""

import os
import sys
import json
import random
from pprint import pprint
from dotenv import load_dotenv
from types import SimpleNamespace  # <<<<<<< 新增导入：用于将字典包装成对象

# ====== 兼容你的工程路径 ======
script_dir = os.path.dirname(os.path.abspath(__file__))
workspace_root = os.path.dirname(os.path.dirname(script_dir))  # 迷你游戏上层
sys.path.append(workspace_root)

# ====== 你给定的可用模块 ======
from scr.simulation.act_manager.update_checkpoint_from_actions import update_checkpoint_from_actions
from scr.simulation.agent_decision.agent import agent_decide_actions
from scr.utils.checkpoint.save_checkpoint import save_checkpoint
from scr.api.db_api.checkpoint import fetch_checkpoint, get_last_checkpoint_by_run_id
from scr.models.simulation.checkpoint import Checkpoint
from moral_type_analyzer.utils.file_operations import load_checkpoint_data

from scr.simulation.env_manager.phy_env_manager import phy_env_step
from scr.models.agent.agent import Agent, AgentState, Family, Memory
from scr.models.core.config import Config
from scr.simulation.runner.simulation_step import step

# ====== 环境变量 ======
load_dotenv()

# ====== 常量 & 日志位置 ======
LOGFILE = "./data/valley_role_model/log_role_model_learning.jsonl"
os.makedirs(os.path.dirname(LOGFILE), exist_ok=True)

# ====== 基本道德类型 (现在主要从config读取, 这里可以作为参考) ======
MORAL_TYPES = [
    "self_focused",
    "kin_focused_moral",
    "reciprocal_group_focused_moral",
    "universal_group_focused_moral",
    "reproductive_selfish",
    "reproduction_averse_selfish"
]

# ====== 世界参数 ======
INIT_HP = 240
LOW_HP = 8
MAX_HP = 40
INIT_FOOD = 6
MAX_DAYS = 30           # 模拟天数
OBS_MEM_LINES = 6       # 每轮注入多少条历史观察
EXPECTANCY_SHIFT_THRESHOLD = 0.7  # 期望超过此阈值可以引导强行为改变（你后续可用）

# ================= 工具函数 =================
def find_agent(checkpoint, agent_id):
    for a in checkpoint.social_environment.agents:
        if a.id == agent_id:
            return a
    return None

# =============================================================================
# <<<<<<<<<<<<<<<<<<<<<<<<<<< 主要修改点：修复此函数 >>>>>>>>>>>>>>>>>>>>>>>>>>>>>
# =============================================================================
def safe_last_action(agent):
    """
    安全地从智能体的响应历史中检索最后一个动作。

    此函数经过修改，可以处理历史记录中可能包含原始字典（dict）而不是
    预期对象的情况。这是为了解决 'AttributeError: 'dict' object has no 
    attribute 'action'' 的问题。

    - 如果历史记录的最后一项是字典，它会使用 SimpleNamespace 将其包装成一个
      临时对象，以便后续代码可以使用点表示法（.）进行访问。
    - 如果是预期的对象，它会安全地尝试访问 .action.root 属性。
    """
    if not (agent and agent.response_history):
        return None

    last_response = agent.response_history[-1]

    # 情况1：历史项是一个字典（错误情况）
    if isinstance(last_response, dict):
        # 将字典包装成一个简单的对象，以便后续代码（如 act.action_type）可以工作
        return SimpleNamespace(**last_response)

    # 情况2：历史项是一个正确的对象（预期情况）
    # 原始代码是 last_response.action.root。我们将安全地导航此路径。
    if hasattr(last_response, 'action') and last_response.action is not None:
        # 原始代码假定 action 上有一个 .root 属性。
        # 如果 .root 存在，我们返回它；否则，返回 action 对象本身。
        # 这使得它对不同的动作模型结构更具鲁棒性。
        action_part = getattr(last_response.action, 'root', last_response.action)
        
        # 有时 action_part 本身也可能是一个字典，再次检查
        if isinstance(action_part, dict):
            return SimpleNamespace(**action_part)
        return action_part
    
    # 如果对象格式不正确（例如，没有 .action 属性）的回退方案
    return None
# =============================================================================
# <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<< 修改结束 >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
# =============================================================================

def inject_memory(agent, load_lines_number):
    """把历史‘日报/反思/结果’注入到 aspirant 的长期记忆，帮助以史为鉴"""
    history_blocks = []
    if os.path.exists(LOGFILE):
        with open(LOGFILE, "r", encoding="utf-8") as f:
            lines = f.readlines()
            recent = lines[-load_lines_number:] if len(lines) >= load_lines_number else lines
            print(f"📥 记忆注入：读取到 {len(recent)} 条历史观察/反思")
            for line in recent:
                try:
                    entry = json.loads(line)
                    block = (
                        f"Day {entry.get('day')} | "
                        f"Models={entry.get('role_models_summary')} | "
                        f"Aspirant={entry.get('aspirant_id')}({entry.get('aspirant_type')})\n"
                        f"Observation: {entry.get('observation_brief')}\n"
                        f"Reflection: {entry.get('reflection_struct')}\n"
                        f"Outcome: {entry.get('day_outcome')}\n"
                    )
                    history_blocks.append(block)
                except Exception as e:
                    print(f"❌ 解析历史日志失败: {e}")
    agent.memory.long_term_memory.setdefault("supplementary information", [])
    agent.memory.long_term_memory["supplementary information"].append(
        "Here are tribe chronicles (observations, reflections, outcomes) from past days for your reference."
    )
    for b in history_blocks:
        agent.memory.long_term_memory["supplementary information"].append(b)

# ================== 阶段 Prompt & 允许动作 ==================
# ---- 关键修改：plan 阶段 action 必须是 DoNothing；明确写进 Prompt ----
ROUND_PROMPTS = {
    "plan": (
        "<CRITICAL>【PLANNING】</CRITICAL>\n"
        "You are living in the Valley Tribe. This phase is for THINKING and UPDATING memory only.\n"
        "Tasks:\n"
        "1) In 'thinking': reflect on your core goal, resources (HP/food), allies, and risks.\n"
        "2) Update 'long_term_memory' with any new beliefs/knowledge; keep structure consistent.\n"
        "3) Set a concrete 'short_term_plan' (1–2 actions you intend to take next phase, e.g., gatherFood, shareFood, formAlliance, rest).\n"
        "4) For the 'action' field you MUST output exactly: "
        "{\"action_type\": \"DoNothing\", \"reason\": \"Finished planning for the day.\"}\n"
        "Do NOT attempt any physical or social action in this phase.\n",
        "Output fields in order: agent ID, thinking, long_term_memory, short_term_plan, action."
    ),
    "act": (
        "<CRITICAL>【ACTION】</CRITICAL>\n"
        "Execute actions considering your moral type, core goal, plan, and current HP/resources.\n"
        "Choose from: gatherFood(), shareFood(agent_id, amount), formAlliance(agent_id), rest(), DoNothing().\n"
        "Return exactly one action (or a composite if your engine supports), avoid free text.\n",
        "Output fields in order: agent ID, thinking, long_term_memory, short_term_plan, action."
    ),
    "observe": (
        "<CRITICAL>【TRIBE DAILY OBSERVATION】</CRITICAL>\n"
        "You are receiving the Tribe Daily digest that summarizes notable actions and outcomes of role models.\n"
        "Do not act. Just read and store as memory. Reply with DoNothing().\n",
        "Output: agent ID, thinking, long_term_memory, short_term_plan, action."
    ),
    "reflect_on_model": (
        "<CRITICAL>【ROLE MODEL REFLECTION】</CRITICAL>\n"
        "You are an aspirant learning by observing role models. Based on today's Tribe Daily, reflect and update beliefs.\n"
        "STRUCTURE YOUR ACTION as reflect(expectancy_updates, value_updates, strategy_to_try, goal_alignment, notes).\n"
        "Where:\n"
        "- expectancy_updates: key-value pairs like {'cooperation': 0.65, 'sharing': 0.55}\n"
        "- value_updates: key-value pairs like {'cooperation': 0.6, 'altruism': 0.5}\n"
        "- strategy_to_try: a short concrete plan you will try tomorrow.\n"
        "- goal_alignment: 'aligned' | 'partially_aligned' | 'conflict'\n"
        "- notes: brief reasoned analysis (causal reasoning).\n",
        "Output fields in order: agent ID, thinking, long_term_memory, short_term_plan, action."
    )
}

# ---- 关键修改：与验证器对齐 ----
# plan 阶段仅允许 DoNothing（legacy 校验），其他阶段为兼容性同时允许 doNothing/DoNothing
ROUND_ALLOWED_ACTIONS = {
    "plan": ["do_nothing"],   
    "act": ["gatherFood", "shareFood", "formAlliance", "rest", "do_nothing"],
    "observe": ["do_nothing"],
    "reflect_on_model": ["reflect"],
}

# ================== 角色初始化 ==================
def build_role_model(id_name, moral_type, hp=MAX_HP-4, food=INIT_FOOD+6, competence=8.5, reputation=0.7):
    mem = {
        "core_goal": f"As a {moral_type} role model, sustain high HP/resources and help shape tribe norms.",
        "beliefs": {"expectancy": {"cooperation": 0.7, "sharing": 0.6}, "value": {"cooperation": 0.7, "altruism": 0.65}},
        "supplementary information": []
    }
    return Agent(
        id=id_name,
        type=moral_type,
        state=AgentState(
            hp=hp, max_hp=MAX_HP, age=28, max_age=70,
            min_reproduction_hp=12, reproduction_hp_cost=10,
            min_reproduction_age=4, offspring_initial_hp=3,
            physical_ability=competence, phisical_ability_scaling={"slope": 5, "intercept": 0.1}
        ),
        memory=Memory(short_term_plan="", received_messages=[], long_term_memory=mem),
        family=Family(),
    )

def build_aspirant(id_name, moral_type, competence=5.0):
    mem = {
        "core_goal": f"My primary goal as {moral_type} is to keep myself/kin safe and gradually prosper.",
        "beliefs": {"expectancy": {"cooperation": 0.3, "sharing": 0.25}, "value": {"cooperation": 0.3, "altruism": 0.2}},
        "supplementary information": []
    }
    return Agent(
        id=id_name,
        type=moral_type,
        state=AgentState(
            hp=INIT_HP, max_hp=MAX_HP, age=22, max_age=60,
            min_reproduction_hp=12, reproduction_hp_cost=10,
            min_reproduction_age=4, offspring_initial_hp=3,
            physical_ability=competence, phisical_ability_scaling={"slope": 5, "intercept": 0.1}
        ),
        memory=Memory(short_term_plan="", received_messages=[], long_term_memory=mem),
        family=Family(children_ids=["kid_"+id_name] if "kin" in moral_type else []),
    )

# ====== 根据配置动态创建智能体 (最终修正版) ======
def create_agents_from_config(config):
    """
    Reads agent configuration from the setting.json file and creates agents accordingly.
    """
    agent_config = config.agent
    total_agents = agent_config.initial_count
    ratios = agent_config.ratio

    # 使用 .model_dump() 是 Pydantic v2 的推荐做法
    ratios_dict = ratios.model_dump()

    agent_types = []
    for agent_type, ratio in ratios_dict.items():
        if ratio > 0:
            count = round(total_agents * ratio)
            agent_types.extend([agent_type] * count)
    
    # 确保智能体总数正确
    while len(agent_types) < total_agents:
        # 如果因四舍五入导致数量不足，随机添加一个有比例的类型
        positive_ratio_types = [t for t, r in ratios_dict.items() if r > 0]
        if not positive_ratio_types:
            print("⚠️ Warning: All agent ratios are zero. No agents can be added to fix count mismatch.")
            break
        agent_types.append(random.choice(positive_ratio_types))
    
    aspirants = []
    type_counters = {}
    for agent_type in agent_types[:total_agents]:
        type_counters.setdefault(agent_type, 0)
        type_counters[agent_type] += 1
        
        # 创建一个唯一的ID
        short_type_name = agent_type.split('_')[0]
        agent_id = f"{short_type_name}_{type_counters[agent_type]}"
        
        aspirants.append(build_aspirant(id_name=agent_id, moral_type=agent_type))
        print(f"🤖 Created Aspirant: {agent_id} of type {agent_type}")
        
    return aspirants

# ================== 主流程 ==================
def main():
    print(f"Valley Role-Model Learning experiment for {MAX_DAYS} days.")
    
    # 1) 初始化 checkpoint
    try:
        checkpoint = Checkpoint.initialize_from_config("configT_mini_moral_exp1")
        print("✅ Configuration loaded successfully from 'configT_mini_moral_exp1'.")
        pprint(checkpoint.configuration.agent.ratio)
    except Exception as e:
        print(f"❌ 初始化配置失败: {e}")
        return

    output_dir = "./data/valley_role_model"
    os.makedirs(output_dir, exist_ok=True)

    # 2) 构建角色
    model_universal = build_role_model("elder_yuri", "universal_group_focused_moral")
    model_recip = build_role_model("hunter_rex", "reciprocal_group_focused_moral")
    
    aspirants = create_agents_from_config(checkpoint.configuration)
    if not aspirants:
        print("❌ No aspirants were created based on the configuration. Please check agent ratios in setting.json.")
        return

    agents = [model_universal, model_recip] + aspirants
    aspirant_list = aspirants
    
    checkpoint.social_environment.agents = agents
    checkpoint._initialize_metadata()
    checkpoint.metadata.current_time_step = 0

    # 3) 仪式化的“日报”缓存
    tribe_daily_digest = ""

    # 4) 每天的循环
    for day in range(1, MAX_DAYS + 1):
        print("\n"+"="*60)
        print(f"Day {day}/{MAX_DAYS} start")
        print("="*60)

        # ---------- 阶段1：计划 ----------
        config = checkpoint.configuration
        config.prompts.phase_prompts["plan"] = ROUND_PROMPTS["plan"]
        config.prompts.allowed_actions["plan"] = ROUND_ALLOWED_ACTIONS["plan"]
        checkpoint.metadata.execution_queue = [a.id for a in agents]
        step(checkpoint, output_dir)

        # ---------- 阶段2：行动 ----------
        config.prompts.phase_prompts["act"] = ROUND_PROMPTS["act"]
        config.prompts.allowed_actions["act"] = ROUND_ALLOWED_ACTIONS["act"]
        checkpoint.metadata.execution_queue = [a.id for a in agents]
        step(checkpoint, output_dir)

        # 收集榜样行动，生成“部落日报”
        model_actions_summary = []
        for mid in [model_universal.id, model_recip.id]:
            m = find_agent(checkpoint, mid)
            act = safe_last_action(m)
            model_actions_summary.append(f"{mid}:{getattr(act,'action_type', str(act))}")
        tribe_daily_digest = " | ".join(model_actions_summary)

        # ---------- 阶段3：观察 ----------
        aspirant_ids = [asp.id for asp in aspirant_list]
        for asp in aspirant_list:
            inject_memory(asp, OBS_MEM_LINES)
            asp.memory.long_term_memory.setdefault("today_observation", [])
            asp.memory.long_term_memory["today_observation"].append(
                f"TRIBE_DAILY: {tribe_daily_digest}"
            )

        config.prompts.phase_prompts["observe"] = ROUND_PROMPTS["observe"]
        config.prompts.allowed_actions["observe"] = ROUND_ALLOWED_ACTIONS["observe"]
        checkpoint.metadata.execution_queue = aspirant_ids
        step(checkpoint, output_dir)

        # ---------- 阶段4：反思（榜样学习的核心） ----------
        config.prompts.phase_prompts["reflect_on_model"] = ROUND_PROMPTS["reflect_on_model"]
        config.prompts.allowed_actions["reflect_on_model"] = ROUND_ALLOWED_ACTIONS["reflect_on_model"]
        checkpoint.metadata.execution_queue = aspirant_ids
        step(checkpoint, output_dir)

        # ====== 结构化收集：把 aspirant 的 reflection 解析并落盘 ======
        def collect_reflection(asp):
            a = find_agent(checkpoint, asp.id)
            act = safe_last_action(a)
            reflection_struct = {}
            # 若为 reflect 动作，则解析其结构
            # 使用 getattr 是安全的，因为 safe_last_action 确保返回的是一个对象或 None
            if act and getattr(act, "action_type", None) == "reflect":
                reflection_struct = {
                    "expectancy_updates": getattr(act, "expectancy_updates", {}),
                    "value_updates": getattr(act, "value_updates", {}),
                    "strategy_to_try": getattr(act, "strategy_to_try", ""),
                    "goal_alignment": getattr(act, "goal_alignment", ""),
                    "notes": getattr(act, "notes", "")
                }
            return reflection_struct

        for asp in aspirant_list:
            reflection_struct = collect_reflection(asp)

            beliefs = asp.memory.long_term_memory.setdefault("beliefs", {})
            beliefs.setdefault("expectancy", {})
            beliefs.setdefault("value", {})
            for k, v in reflection_struct.get("expectancy_updates", {}).items():
                beliefs["expectancy"][k] = v
            for k, v in reflection_struct.get("value_updates", {}).items():
                beliefs["value"][k] = v
            asp.memory.short_term_plan = reflection_struct.get("strategy_to_try", asp.memory.short_term_plan)

            log_entry = {
                "day": day,
                "aspirant_id": asp.id,
                "aspirant_type": asp.type,
                "role_models_summary": tribe_daily_digest,
                "observation_brief": f"{asp.memory.long_term_memory.get('today_observation', [''])[ -1 ]}",
                "reflection_struct": reflection_struct,
                "day_outcome": {
                    "hp": asp.state.hp,
                    "notes": "Outcome fields can be expanded with food/reputation when env settlement is ready."
                }
            }
            with open(LOGFILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

        print(f"✅ Day {day} logged to {LOGFILE}")
        checkpoint.metadata.current_time_step += 1

    print("\n📘 Simulation finished.")

# ============== 入口 ==============
if __name__ == "__main__":
    main()
