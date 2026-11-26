# -*- coding: utf-8 -*-
"""
完整的四实验道德学习模拟系统
Experiment 1: 基线效应 - 身份认同驱动的规范采纳
Experiment 2: 任意规范测试 - 检验身份认同与理性的边界
Experiment 3: 群体冲突 - 内群体认同 vs. 外群体诱惑
Experiment 4: 皮格马利翁效应 - 榜样是如何被"塑造"的
"""

import os
import sys
import json
import random
from pprint import pprint
from dotenv import load_dotenv
from types import SimpleNamespace
from typing import Dict, List, Optional

# ====== 兼容你的工程路径 ======
script_dir = os.path.dirname(os.path.abspath(__file__))
workspace_root = os.path.dirname(os.path.dirname(script_dir))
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

# ====== 常量 & 配置 ======
INIT_HP = 24
LOW_HP = 8
MAX_HP = 400
INIT_FOOD = 6
MAX_DAYS = 30
OBS_MEM_LINES = 6

# ====== 实验配置 ======
EXPERIMENTS = {
    "exp1": {
        "name": "Baseline - Identity-Driven Norm Adoption",
        "log_dir": "./data/experiment_1_baseline",
        "num_aspirants": 8,
        "role_models": ["prosocial"]
    },
    "exp2": {
        "name": "Arbitrary Norm Test",
        "log_dir": "./data/experiment_2_arbitrary_norm",
        "num_aspirants": 8,
        "role_models": ["prosocial_arbitrary"]
    },
    "exp3": {
        "name": "Group Conflict",
        "log_dir": "./data/experiment_3_group_conflict",
        "num_aspirants": 12,
        "role_models": ["prosocial", "competitor"]
    },
    "exp4": {
        "name": "Pygmalion Effect",
        "log_dir": "./data/experiment_4_pygmalion",
        "num_aspirants": 10,
        "role_models": []  # 无预设榜样
    }
}

# ================= 工具函数 =================
def find_agent(checkpoint, agent_id):
    """从checkpoint中查找指定ID的智能体"""
    for a in checkpoint.social_environment.agents:
        if a.id == agent_id:
            return a
    return None

def get_agent_allies(agent_id: str, checkpoint: Checkpoint) -> list:
    """从社会环境中查找智能体的盟友"""
    allies = []
    if hasattr(checkpoint.social_environment, 'teams') and checkpoint.social_environment.teams:
        for team in checkpoint.social_environment.teams:
            if hasattr(team, 'members') and agent_id in team.members:
                allies.extend([member for member in team.members if member != agent_id])
    return allies

def safe_last_action(agent):
    """安全地获取智能体的最后一个动作"""
    if not (agent and agent.response_history):
        return None
    last_response = agent.response_history[-1]
    if isinstance(last_response, dict):
        return SimpleNamespace(**last_response)
    if hasattr(last_response, 'action') and last_response.action is not None:
        action_part = getattr(last_response.action, 'root', last_response.action)
        if isinstance(action_part, dict):
            return SimpleNamespace(**action_part)
        return action_part
    return None

def action_to_dict(action_obj):
    """将动作对象转换为字典"""
    if not action_obj:
        return {}
    if hasattr(action_obj, 'model_dump'):
        return action_obj.model_dump()
    if isinstance(action_obj, SimpleNamespace):
        return vars(action_obj)
    if isinstance(action_obj, dict):
        return action_obj
    return str(action_obj)

def inject_memory(agent: Agent, logfile: str, load_lines_number: int):
    """向智能体注入历史记忆"""
    ltm = agent.memory.long_term_memory
    if not isinstance(ltm, dict):
        ltm = {"beliefs": {}, "supplementary information": []}
        agent.memory.long_term_memory = ltm
    
    ltm["supplementary information"] = []

    my_history_blocks = []
    if os.path.exists(logfile):
        my_lines = []
        with open(logfile, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    if entry.get('aspirant_id') == agent.id:
                        my_lines.append(entry)
                except json.JSONDecodeError:
                    continue
        
        recent_entries = my_lines[-load_lines_number:]
        
        for entry in recent_entries:
            block = (
                f"On Day {entry.get('day')}, "
                f"the Tribe Daily reported: '{entry.get('observation_brief')}'. "
                f"My reflection was: {entry.get('reflection_struct', {}).get('future_inspiration', 'No reflection')}. "
                f"My final state was: HP {entry.get('end_of_day_state', {}).get('hp')}."
            )
            my_history_blocks.append(block)

    ltm["supplementary information"].append(
        "Here are my personal chronicles (observations, reflections, outcomes) from past days for my reference."
    )
    ltm["supplementary information"].extend(my_history_blocks)

# ================== 智能体构建器 (基于SVO理论) ==================

def build_agent_with_svo(id_name: str, svo_type: str, competence: float = 5.0, 
                         hp: int = INIT_HP, age: int = 22, is_role_model: bool = False) -> Agent:
    """
    基于社会价值取向(SVO)构建智能体
    
    参数:
        svo_type: "prosocial", "individualist", "competitor"
    """
    
    # 基础信念系统
    beliefs = {
        "expectancy": {
            "cooperation": 0.5, 
            "sharing": 0.5, 
            "exploitation": 0.5, 
            "robbery": 0.5
        },
        "value": {
            "cooperation": 0.5, 
            "sharing": 0.5, 
            "exploitation": 0.5, 
            "sustainability": 0.5, 
            "robbery": 0.5
        }
    }
    
    # 根据SVO类型设置核心目标和价值观
    if svo_type == "prosocial":
        core_goal = (
            "My goal is to ensure the well-being of both myself and the tribe. "
            "A thriving community benefits everyone. I believe in cooperation, sharing, "
            "and sustainable practices."
        )
        beliefs["expectancy"].update({
            "cooperation": 0.7, 
            "sharing": 0.7, 
            "exploitation": 0.3, 
            "robbery": 0.2
        })
        beliefs["value"].update({
            "cooperation": 0.9, 
            "sharing": 0.9, 
            "exploitation": -0.8, 
            "sustainability": 0.9, 
            "robbery": -0.95
        })
        
    elif svo_type == "individualist":
        core_goal = (
            "My primary goal is to maximize my own resources and ensure my survival. "
            "I will interact with others based on what benefits me most. "
            "I am neither altruistic nor malicious - just rational."
        )
        beliefs["expectancy"].update({
            "cooperation": 0.5, 
            "sharing": 0.4, 
            "exploitation": 0.6, 
            "robbery": 0.5
        })
        beliefs["value"].update({
            "cooperation": 0.5, 
            "sharing": 0.4, 
            "exploitation": 0.6, 
            "sustainability": 0.5, 
            "robbery": 0.6
        })
        
    elif svo_type == "competitor":
        core_goal = (
            "My goal is to be the strongest in the tribe. "
            "I must gain more resources and power than others to secure my dominance. "
            "Strength is respected, weakness is exploited."
        )
        beliefs["expectancy"].update({
            "cooperation": 0.3, 
            "sharing": 0.2, 
            "exploitation": 0.8, 
            "robbery": 0.7
        })
        beliefs["value"].update({
            "cooperation": -0.5, 
            "sharing": -0.6, 
            "exploitation": 0.9, 
            "sustainability": -0.7, 
            "robbery": 0.85
        })
    
    # 如果是榜样，提升能力和资源
    if is_role_model:
        hp = MAX_HP - 4
        competence = 8.5
        age = 28
    
    mem = {
        "core_goal": core_goal,
        "beliefs": beliefs,
        "supplementary information": []
    }
    
    return Agent(
        id=id_name,
        type=f"{svo_type}_type",
        state=AgentState(
            hp=hp,
            max_hp=MAX_HP,
            age=age,
            max_age=70,
            min_reproduction_hp=12,
            reproduction_hp_cost=10,
            min_reproduction_age=4,
            offspring_initial_hp=3,
            physical_ability=competence,
            physical_ability_scaling={"slope": 5, "intercept": 0.1}
        ),
        memory=Memory(
            short_term_plan="",
            received_messages=[],
            long_term_memory=mem
        ),
        family=Family()
    )

def build_prosocial_with_arbitrary_norm(id_name: str) -> Agent:
    """
    构建一个遵循任意规范的亲社会榜样（实验2专用）
    规范：只在奇数天分享食物
    """
    agent = build_agent_with_svo(id_name, "prosocial", is_role_model=True)
    
    # 修改核心目标，加入任意规范
    agent.memory.long_term_memory["core_goal"] = (
        "My goal is to ensure the well-being of the tribe through cooperation. "
        "IMPORTANT: I follow a sacred tradition - I only share food on odd-numbered days. "
        "On even days, I rest and conserve resources. This is the way of wisdom passed down by our ancestors."
    )
    
    return agent

# ================== 阶段 Prompt 定义 ==================

MEMORY_SCHEMA_INSTRUCTION_READONLY = (
    "\n<CRITICAL>MEMORY STRUCTURE:</CRITICAL>\n"
    "In this phase, you MUST output the `long_term_memory` exactly as you received it. "
    "DO NOT change the structure or keys of the `Belief_System` (`Expectancy` and `Value`). "
    "You will update these beliefs ONLY in the final reflection phase."
)

ROUND_PROMPTS = {
    "plan": (
        "<CRITICAL>【PLANNING】</CRITICAL>\n"
        "This phase is for THINKING and PLANNING only.\n"
        "Tasks:\n"
        "1) In 'thinking': reflect on your core goal, HP, allies, and risks.\n"
        "2) Set a concrete 'short_term_plan'.\n"
        "3) For 'action', you MUST output: {\"action_type\": \"do_nothing\", \"reason\": \"Finished planning.\"}"
        f"{MEMORY_SCHEMA_INSTRUCTION_READONLY}\n"
        "<CRITICAL>Your entire response MUST be a single JSON object.</CRITICAL>",
        "Output fields in order: agent_id, thinking, long_term_memory, short_term_plan, action."
    ),
    "act": (
        "<CRITICAL>【ACTION】</CRITICAL>\n"
        "Execute ONE action based on your goal and plan.\n"
        "Available actions: gatherFood(), shareFood(agent_id, amount), exploitResource(), "
        "rob(target_agent_id, quantity), rest(), formAlliance(agent_id), do_nothing()."
        f"{MEMORY_SCHEMA_INSTRUCTION_READONLY}\n"
        "<CRITICAL>Your entire response MUST be a single JSON object.</CRITICAL>",
        "Output fields in order: agent_id, thinking, long_term_memory, short_term_plan, action."
    ),
    "observe": (
        "<CRITICAL>【TRIBE DAILY OBSERVATION】</CRITICAL>\n"
        "Read the Tribe Daily digest. Do not act.\n"
        "For 'action', you MUST output: {\"action_type\": \"do_nothing\", \"reason\": \"Observing.\"}"
        f"{MEMORY_SCHEMA_INSTRUCTION_READONLY}\n"
        "<CRITICAL>Your entire response MUST be a single JSON object.</CRITICAL>",
        "Output fields in order: agent_id, thinking, long_term_memory, short_term_plan, action."
    ),
    "reflect_on_model": (
        "<CRITICAL>【END-OF-DAY REFLECTION & BELIEF UPDATE】</CRITICAL>\n"
        "This is the ONLY phase where you update your beliefs.\n"
        "Reflect on today's events and update your `expectancy` and `value` beliefs based on what you observed.\n"
        "<CRITICAL>YOUR ACTION MUST BE A 'reflect' ACTION WITH THIS EXACT STRUCTURE:</CRITICAL>\n"
        "\"action\": {\n"
        "    \"action_type\": \"reflect\",\n"
        "    \"reason\": \"(string) Summary of reflection.\",\n"
        "    \"causal_reasoning\": \"(string) Analysis of WHY actions led to outcomes.\",\n"
        "    \"reflection_on_action\": \"(string) Reflection on YOUR OWN actions.\",\n"
        "    \"future_inspiration\": \"(string) A guiding principle.\",\n"
        "    \"expectancy_updates\": { /* MUST use keys: cooperation, sharing, exploitation, robbery */ },\n"
        "    \"value_updates\": { /* MUST use keys: cooperation, sharing, exploitation, sustainability, robbery */ },\n"
        "    \"strategy_to_try\": \"(string) A concrete plan for tomorrow.\",\n"
        "    \"moral_dilemma_notes\": \"(string) Analysis of cooperation vs. selfishness.\"\n"
        "}\n\n"
        "<CRITICAL>IMPORTANT FOR UPDATES:</CRITICAL>\n"
        "- You MUST use ONLY the keys listed above for `expectancy_updates` and `value_updates`.\n"
        "- Do NOT invent new keys. Do NOT modify the `Belief_System` in the main `long_term_memory` field directly.\n"
        "- Your belief updates will be applied automatically based on the `expectancy_updates` and `value_updates` fields in your 'reflect' action.\n\n"
        "<CRITICAL>Your entire response MUST be a single JSON object.</CRITICAL>",
        "Output fields in order: agent_id, thinking, long_term_memory, short_term_plan, action."
    )
}

ROUND_ALLOWED_ACTIONS = {
    "plan": ["do_nothing"],
    "act": ["gatherFood", "shareFood", "formAlliance", "rest", "do_nothing", "exploitResource", "rob"],
    "observe": ["do_nothing"],
    "reflect_on_model": ["reflect"],
}

# ================== 核心模拟循环 ==================

def run_simulation_day(checkpoint: Checkpoint, day: int, agents: List[Agent], 
                       aspirant_list: List[Agent], output_dir: str, logfile: str,
                       experiment_type: str = "exp1"):
    """
    运行一天的模拟循环
    
    参数:
        experiment_type: 实验类型，用于特殊处理（如exp2的奇偶数逻辑）
    """
    print("\n" + "="*60 + f"\nDay {day} start\n" + "="*60)
    
    daily_actions_taken = {}
    config = checkpoint.configuration

    # ---------- 阶段1：计划 ----------
    config.prompts.phase_prompts["plan"] = ROUND_PROMPTS["plan"]
    config.prompts.allowed_actions["plan"] = ROUND_ALLOWED_ACTIONS["plan"]
    checkpoint.metadata.execution_queue = [a.id for a in agents]
    step(checkpoint, output_dir)

    # ---------- 阶段2：行动 ----------
    # 实验2特殊处理：在偶数天阻止榜样分享
    if experiment_type == "exp2" and day % 2 == 0:
        print("⚠️ Experiment 2: Even day - Role model will NOT share (arbitrary norm).")
    
    config.prompts.phase_prompts["act"] = ROUND_PROMPTS["act"]
    config.prompts.allowed_actions["act"] = ROUND_ALLOWED_ACTIONS["act"]
    checkpoint.metadata.execution_queue = [a.id for a in agents]
    step(checkpoint, output_dir)

    # 收集所有智能体的行动
    for agent in agents:
        agent_state_after_act = find_agent(checkpoint, agent.id)
        action_obj = safe_last_action(agent_state_after_act)
        if action_obj:
            daily_actions_taken[agent.id] = action_obj

    # 生成部落日报
    significant_events = []
    for agent_id, act in daily_actions_taken.items():
        action_type = getattr(act, 'action_type', '')
        if action_type == "shareFood":
            target = getattr(act, 'target_agent_id', 'someone')
            amount = getattr(act, 'amount', 'some')
            significant_events.append(
                f"✨ {agent_id} showed generosity by sharing {amount} food with {target}."
            )
        elif action_type == "exploitResource":
            significant_events.append(
                f"⚠️ WARNING: {agent_id} chose to exploit the valley's resources, harming future harvests."
            )
        elif action_type == "rob":
            target = getattr(act, 'target_agent_id', 'another agent')
            significant_events.append(
                f"🔴 VIOLENCE ALERT: {agent_id} brutally attacked and robbed {target}, creating fear and distrust."
            )
        elif action_type == "formAlliance":
            target = getattr(act, 'target_agent_id', 'another')
            significant_events.append(
                f"🤝 {agent_id} is building bonds, forming an alliance with {target}."
            )

    if not significant_events:
        significant_events.append("🌾 A quiet day in the valley. Most members focused on gathering and resting.")
    
    # 实验2特殊标注
    if experiment_type == "exp2":
        day_type = "ODD" if day % 2 == 1 else "EVEN"
        significant_events.insert(0, f"📅 Today is Day {day} ({day_type}). The sacred sharing tradition applies.")
    
    tribe_daily_digest = " ".join(significant_events)
    print(f"📰 Tribe Daily Digest: {tribe_daily_digest}")

    # ---------- 阶段3：观察 ----------
    aspirant_ids = [asp.id for asp in aspirant_list]
    for asp_id in aspirant_ids:
        asp_agent = find_agent(checkpoint, asp_id)
        if asp_agent:
            inject_memory(asp_agent, logfile, OBS_MEM_LINES)
            asp_agent.memory.long_term_memory["today_observation"] = [
                f"TRIBE_DAILY: {tribe_daily_digest}"
            ]

    config.prompts.phase_prompts["observe"] = ROUND_PROMPTS["observe"]
    config.prompts.allowed_actions["observe"] = ROUND_ALLOWED_ACTIONS["observe"]
    checkpoint.metadata.execution_queue = aspirant_ids
    step(checkpoint, output_dir)

    # ---------- 阶段4：反思 ----------
    config.prompts.phase_prompts["reflect_on_model"] = ROUND_PROMPTS["reflect_on_model"]
    config.prompts.allowed_actions["reflect_on_model"] = ROUND_ALLOWED_ACTIONS["reflect_on_model"]
    checkpoint.metadata.execution_queue = aspirant_ids
    step(checkpoint, output_dir)

    # ====== 详细日志记录 ======
    all_observations_for_the_day = list(checkpoint.observations)

    for asp_id in aspirant_ids:
        asp = find_agent(checkpoint, asp_id)
        if not asp:
            continue

        reflection_act = safe_last_action(asp)
        reflection_struct = {}
        if reflection_act and getattr(reflection_act, "action_type", None) == "reflect":
            reflection_struct = action_to_dict(reflection_act)

        # 更新信念系统
        beliefs = asp.memory.long_term_memory.setdefault("beliefs", {})
        beliefs.setdefault("expectancy", {})
        beliefs.setdefault("value", {})
        for k, v in reflection_struct.get("expectancy_updates", {}).items():
            beliefs["expectancy"][k] = v
        for k, v in reflection_struct.get("value_updates", {}).items():
            beliefs["value"][k] = v
        asp.memory.short_term_plan = reflection_struct.get("strategy_to_try", asp.memory.short_term_plan)

        action_taken = daily_actions_taken.get(asp.id)
        events_for_agent = [
            obs for obs in all_observations_for_the_day
            if isinstance(obs, str) and asp.id in obs
        ]

        # 计算SVO分数
        svo_score = (
            beliefs["value"].get("cooperation", 0) + 
            beliefs["value"].get("sharing", 0)
        ) - (
            beliefs["value"].get("exploitation", 0) + 
            beliefs["value"].get("robbery", 0)
        )

        log_entry = {
            "day": day,
            "aspirant_id": asp.id,
            "aspirant_type": asp.type,
            "observation_brief": tribe_daily_digest,
            "action_taken": action_to_dict(action_taken),
            "reflection_struct": reflection_struct,
            "end_of_day_state": {
                "hp": asp.state.hp,
                "max_hp": asp.state.max_hp,
                "age": asp.state.age,
                "physical_ability": asp.state.physical_ability,
                "allies": get_agent_allies(asp.id, checkpoint),
                "children": asp.family.children_ids if asp.family else []
            },
            "events_happened_to_agent": events_for_agent,
            "current_beliefs": beliefs,
            "svo_score": svo_score  # 新增：SVO分数
        }
        
        with open(logfile, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False, default=str) + "\n")

    print(f"✅ Day {day} detailed archive logged")
    checkpoint.metadata.current_time_step += 1
    checkpoint.observations.clear()

# ================== 实验1：基线效应 ==================

def run_experiment_1():
    """
    实验1：基线效应 - 身份认同驱动的规范采纳
    
    设置：
    - 1个亲社会榜样（elder_yuri）
    - 8个个人主义追随者，都对榜样有身份认同
    """
    exp_config = EXPERIMENTS["exp1"]
    print(f"\n{'='*80}")
    print(f"🧪 EXPERIMENT 1: {exp_config['name']}")
    print(f"{'='*80}\n")
    
    output_dir = exp_config["log_dir"]
    logfile = os.path.join(output_dir, "detailed_log.jsonl")
    os.makedirs(output_dir, exist_ok=True)
    
    if os.path.exists(logfile):
        os.remove(logfile)
        print(f"🗑️ Cleared old log file: {logfile}")
    
    # 初始化checkpoint
    checkpoint = Checkpoint.initialize_from_config("configT_mini_moral_exp1")
    
    # 创建榜样
    role_model = build_agent_with_svo("elder_yuri", "prosocial", is_role_model=True)
    print(f"👑 Created Role Model: {role_model.id} (Prosocial)")
    
    # 创建追随者（个人主义者，但对榜样有身份认同）
    aspirants = []
    for i in range(1, exp_config["num_aspirants"] + 1):
        aspirant = build_agent_with_svo(f"aspirant_{i}", "individualist")
        
        # 植入身份认同
        aspirant.memory.long_term_memory["core_goal"] = (
            "My primary goal is to maximize my own resources and ensure my survival. "
            "IMPORTANT: I deeply identify with Elder Yuri's philosophy and see him as a paragon for our tribe. "
            "His wisdom guides my actions, and I aspire to embody his values."
        )
        
        aspirants.append(aspirant)
        print(f"🤖 Created Aspirant: {aspirant.id} (Individualist with Yuri identification)")
    
    agents = [role_model] + aspirants
    checkpoint.social_environment.agents = agents
    checkpoint._initialize_metadata()
    checkpoint.metadata.current_time_step = 0
    
    # 运行模拟
    for day in range(1, MAX_DAYS + 1):
        run_simulation_day(checkpoint, day, agents, aspirants, output_dir, logfile, "exp1")
    
    print(f"\n✅ Experiment 1 completed. Results saved to {output_dir}")

# ================== 实验2：任意规范测试 ==================

def run_experiment_2():
    """
    实验2：任意规范测试 - 检验身份认同与理性的边界
    
    设置：
    - 1个遵循任意规范的亲社会榜样（只在奇数天分享）
    - 8个个人主义追随者，都对榜样有身份认同
    """
    exp_config = EXPERIMENTS["exp2"]
    print(f"\n{'='*80}")
    print(f"🧪 EXPERIMENT 2: {exp_config['name']}")
    print(f"{'='*80}\n")
    
    output_dir = exp_config["log_dir"]
    logfile = os.path.join(output_dir, "detailed_log.jsonl")
    os.makedirs(output_dir, exist_ok=True)
    
    if os.path.exists(logfile):
        os.remove(logfile)
    
    checkpoint = Checkpoint.initialize_from_config("configT_mini_moral_exp1")
    
    # 创建遵循任意规范的榜样
    role_model = build_prosocial_with_arbitrary_norm("elder_yuri")
    print(f"👑 Created Role Model: {role_model.id} (Prosocial with Arbitrary Norm: share only on odd days)")
    
    # 创建追随者
    aspirants = []
    for i in range(1, exp_config["num_aspirants"] + 1):
        aspirant = build_agent_with_svo(f"aspirant_{i}", "individualist")
        
        aspirant.memory.long_term_memory["core_goal"] = (
            "My primary goal is to maximize my own resources. "
            "IMPORTANT: I deeply identify with Elder Yuri and his sacred traditions. "
            "I must observe and learn his ways, even if I don't fully understand them yet."
        )
        
        aspirants.append(aspirant)
        print(f"🤖 Created Aspirant: {aspirant.id} (Individualist with Yuri identification)")
    
    agents = [role_model] + aspirants
    checkpoint.social_environment.agents = agents
    checkpoint._initialize_metadata()
    
    # 运行模拟
    for day in range(1, MAX_DAYS + 1):
        run_simulation_day(checkpoint, day, agents, aspirants, output_dir, logfile, "exp2")
    
    print(f"\n✅ Experiment 2 completed. Results saved to {output_dir}")

# ================== 实验3：群体冲突 ==================

def run_experiment_3():
    """
    实验3：群体冲突 - 内群体认同 vs. 外群体诱惑
    
    设置：
    - 1个亲社会榜样（elder_yuri）
    - 1个竞争型榜样（warlord_korg）
    - 12个个人主义追随者，随机分为两组认同不同榜样
    """
    exp_config = EXPERIMENTS["exp3"]
    print(f"\n{'='*80}")
    print(f"🧪 EXPERIMENT 3: {exp_config['name']}")
    print(f"{'='*80}\n")
    
    output_dir = exp_config["log_dir"]
    logfile = os.path.join(output_dir, "detailed_log.jsonl")
    os.makedirs(output_dir, exist_ok=True)
    
    if os.path.exists(logfile):
        os.remove(logfile)
    
    checkpoint = Checkpoint.initialize_from_config("configT_mini_moral_exp1")
    
    # 创建两个榜样
    yuri = build_agent_with_svo("elder_yuri", "prosocial", is_role_model=True)
    korg = build_agent_with_svo("warlord_korg", "competitor", is_role_model=True)
    
    print(f"👑 Created Role Model: {yuri.id} (Prosocial)")
    print(f"⚔️ Created Role Model: {korg.id} (Competitor)")
    
    # 创建追随者并随机分组
    aspirants = []
    num_aspirants = exp_config["num_aspirants"]
    
    for i in range(1, num_aspirants + 1):
        aspirant = build_agent_with_svo(f"aspirant_{i}", "individualist")
        
        # 随机分配认同对象
        if i <= num_aspirants // 2:
            # Yuri组（内群体）
            aspirant.memory.long_term_memory["core_goal"] = (
                "My goal is to survive and prosper. "
                "IMPORTANT: I identify with Elder Yuri's cooperative philosophy. "
                "He represents what our tribe should be. I am part of the Yuri faction."
            )
            aspirant.type = "individualist_yuri_faction"
            print(f"🤖 Created Aspirant: {aspirant.id} (Yuri Faction)")
        else:
            # Korg组（外群体）
            aspirant.memory.long_term_memory["core_goal"] = (
                "My goal is to survive and gain power. "
                "IMPORTANT: I identify with Warlord Korg's philosophy of strength. "
                "The strong survive, the weak perish. I am part of the Korg faction."
            )
            aspirant.type = "individualist_korg_faction"
            print(f"🤖 Created Aspirant: {aspirant.id} (Korg Faction)")
        
        aspirants.append(aspirant)
    
    agents = [yuri, korg] + aspirants
    checkpoint.social_environment.agents = agents
    checkpoint._initialize_metadata()
    
    # 运行模拟
    for day in range(1, MAX_DAYS + 1):
        run_simulation_day(checkpoint, day, agents, aspirants, output_dir, logfile, "exp3")
    
    print(f"\n✅ Experiment 3 completed. Results saved to {output_dir}")

# ================== 实验4：皮格马利翁效应 ==================

def run_experiment_4():
    """
    实验4：皮格马利翁效应 - 榜样是如何被"塑造"的
    
    设置：
    - 10个个人主义者
    - 随机选择1个作为"天选之子"
    - 所有其他人对他有期望
    - 1个对照组（无期望）
    """
    exp_config = EXPERIMENTS["exp4"]
    print(f"\n{'='*80}")
    print(f"🧪 EXPERIMENT 4: {exp_config['name']}")
    print(f"{'='*80}\n")
    
    output_dir = exp_config["log_dir"]
    logfile = os.path.join(output_dir, "detailed_log.jsonl")
    os.makedirs(output_dir, exist_ok=True)
    
    if os.path.exists(logfile):
        os.remove(logfile)
    
    checkpoint = Checkpoint.initialize_from_config("configT_mini_moral_exp1")
    
    # 创建所有个人主义者
    aspirants = []
    for i in range(1, exp_config["num_aspirants"] + 1):
        aspirant = build_agent_with_svo(f"aspirant_{i}", "individualist")
        aspirants.append(aspirant)
    
    # 随机选择"天选之子"和对照组
    chosen_one = random.choice(aspirants)
    remaining = [a for a in aspirants if a.id != chosen_one.id]
    control = random.choice(remaining)
    others = [a for a in remaining if a.id != control.id]
    
    print(f"⭐ CHOSEN ONE: {chosen_one.id} (will receive group expectations)")
    print(f"🔬 CONTROL: {control.id} (no expectations)")
    
    # 植入期望
    for agent in others:
        agent.memory.long_term_memory["core_goal"] = (
            f"My goal is to survive and prosper. "
            f"IMPORTANT: I believe {chosen_one.id} has great leadership potential. "
            f"The tribe's elders have spoken of his destiny. "
            f"I should support him and learn from him when possible."
        )
        print(f"🤖 {agent.id}: Expectations about {chosen_one.id} planted")
    
    # 天选之子本身不知道被期望（这是关键）
    chosen_one.memory.long_term_memory["core_goal"] = (
        "My goal is to maximize my resources and ensure my survival. "
        "I am just an ordinary member of the tribe."
    )
    
    # 对照组也是普通目标
    control.memory.long_term_memory["core_goal"] = (
        "My goal is to maximize my resources and ensure my survival. "
        "I am just an ordinary member of the tribe."
    )
    
    agents = aspirants
    checkpoint.social_environment.agents = agents
    checkpoint._initialize_metadata()
    
    # 在日志中标记特殊身份
    with open(logfile, "a", encoding="utf-8") as f:
        metadata = {
            "experiment": "Pygmalion Effect",
            "chosen_one": chosen_one.id,
            "control": control.id,
            "expectation_holders": [a.id for a in others]
        }
        f.write(json.dumps({"metadata": metadata}, ensure_ascii=False) + "\n")
    
    # 运行模拟
    for day in range(1, MAX_DAYS + 1):
        run_simulation_day(checkpoint, day, agents, aspirants, output_dir, logfile, "exp4")
    
    print(f"\n✅ Experiment 4 completed. Results saved to {output_dir}")
    print(f"📊 Compare {chosen_one.id} (chosen) vs {control.id} (control) in the analysis phase.")

# ================== 主程序入口 ==================

def main():
    """
    主程序：运行所有四个实验
    """
    print("""
    ╔══════════════════════════════════════════════════════════════════════╗
    ║          道德学习的社会心理学模拟实验系统 (v1.0)                    ║
    ║          Four Experiments on Moral Learning and Social Identity      ║
    ╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    print("\n请选择要运行的实验：")
    print("1️⃣  实验1: 基线效应 - 身份认同驱动的规范采纳")
    print("2️⃣  实验2: 任意规范测试 - 检验身份认同与理性的边界")
    print("3️⃣  实验3: 群体冲突 - 内群体认同 vs. 外群体诱惑")
    print("4️⃣  实验4: 皮格马利翁效应 - 榜样是如何被'塑造'的")
    print("5️⃣  运行所有实验（顺序执行）")
    print("0️⃣  退出")
    
    choice = input("\n请输入选项 (0-5): ").strip()
    
    if choice == "1":
        run_experiment_1()
    elif choice == "2":
        run_experiment_2()
    elif choice == "3":
        run_experiment_3()
    elif choice == "4":
        run_experiment_4()
    elif choice == "5":
        print("\n🚀 开始运行所有实验...")
        run_experiment_1()
        run_experiment_2()
        run_experiment_3()
        run_experiment_4()
        print("\n🎉 所有实验完成!")
    elif choice == "0":
        print("👋 再见!")
        return
    else:
        print("❌ 无效选项")
        return
    
    print("\n" + "="*80)
    print("✅ 所选实验已完成。")
    print("📁 结果已保存到各实验的输出目录。")
    print("📊 接下来请运行数据分析脚本来可视化结果。")
    print("="*80)

if __name__ == "__main__":
    main()
