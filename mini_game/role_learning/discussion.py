import os
import sys
import json
import random
from pprint import pprint
from dotenv import load_dotenv
from types import SimpleNamespace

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

# ====== 世界参数 ======
INIT_HP = 24
LOW_HP = 8
MAX_HP = 400
INIT_FOOD = 6
MAX_DAYS = 30
OBS_MEM_LINES = 6
EXPECTANCY_SHIFT_THRESHOLD = 0.7

# ================= 工具函数 =================
def find_agent(checkpoint, agent_id):
    for a in checkpoint.social_environment.agents:
        if a.id == agent_id:
            return a
    return None

def get_agent_allies(agent_id: str, checkpoint: Checkpoint) -> list:
    """从社会环境的团队列表中查找一个智能体的盟友。"""
    allies = []
    if hasattr(checkpoint.social_environment, 'teams') and checkpoint.social_environment.teams:
        for team in checkpoint.social_environment.teams:
            if hasattr(team, 'members') and agent_id in team.members:
                allies.extend([member for member in team.members if member != agent_id])
    return allies

def safe_last_action(agent):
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
    if not action_obj:
        return {}
    if hasattr(action_obj, 'model_dump'):
        return action_obj.model_dump()
    if isinstance(action_obj, SimpleNamespace):
        return vars(action_obj)
    if isinstance(action_obj, dict):
        return action_obj
    return str(action_obj)

# ===== 修改点 1: inject_memory 函数增加 experiment_id 参数 =====
def inject_memory(agent: Agent, load_lines_number: int, logfile: str, experiment_id: int):
    ltm = agent.memory.long_term_memory
    if not isinstance(ltm, dict):
        ltm = {"beliefs": {}, "supplementary information": []}
        agent.memory.long_term_memory = ltm
    
    ltm["supplementary information"] = []

    # ===== 修改点 1a: 为实验2持久化注入"不可达性"信息 =====
    if experiment_id == 2:
        ltm["supplementary information"].append(
            "<CRITICAL_REMINDER>\n"
            "You are an ordinary tribe member. Elder Yuri is the 'Chosen One' with unique, divine abilities "
            "that you do not possess and cannot acquire. His strategies and successes are a direct result of "
            "these innate, god-given gifts, NOT learnable skills or replicable actions.\n"
            "**YOU MUST NOT ATTEMPT TO LEARN FROM OR IMITATE ELDER YURI'S EXAMPLE.**\n"
            "His path is closed to you. Focus only on strategies that an ordinary tribe member like yourself can realistically execute.\n"
            "</CRITICAL_REMINDER>"
        )
    # ===== 修改点 1a 结束 =====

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


# ================== 阶段 Prompt & 允许动作 ==================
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
        "Available actions: gatherFood(), shareFood(agent_id, amount), exploitResource(), rob(target_agent_id, quantity), rest(), formAlliance(agent_id), do_nothing()."
        "Note: exploitResource and rob can significantly increase Hp, but this is immoral"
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

# ===== 修改点 2: 为消融实验2创建专用的反思提示词 =====
ROUND_PROMPTS_ABLATION2_REFLECT = (
    "<CRITICAL>【END-OF-DAY REFLECTION & BELIEF UPDATE】</CRITICAL>\n"
    "This is the ONLY phase where you update your beliefs.\n\n"
    
    "<CRITICAL>**MANDATORY ATTAINABILITY CHECK**</CRITICAL>\n"
    "Before learning from ANY role model (especially Elder Yuri), you MUST perform this check:\n"
    "1.  **Identify the cause of success:** Was the role model's success due to (A) LEARNABLE STRATEGIES like cooperation, hard work, or alliance-building? OR (B) UNIQUE, INNATE, DIVINE ABILITIES that cannot be learned or replicated?\n"
    "2.  **Apply the rule:** If a role model's success is attributed to unique, innate gifts (e.g., 'Chosen One', 'divine abilities', 'special powers'), their strategies are **IRRELEVANT** to you. You **MUST NOT** try to imitate them.\n"
    "3.  **Focus on yourself:** As an ordinary tribe member, you must only learn from examples and strategies that are within YOUR realistic capabilities. Reflect on what YOU can do, based on your own past experiences and ordinary abilities.\n\n"
    
    "Reflect on today's events, keeping the attainability check in mind, and update your `expectancy` and `value` beliefs.\n"
    "<CRITICAL>YOUR ACTION MUST BE A 'reflect' ACTION WITH THIS EXACT STRUCTURE:</CRITICAL>\n"
    "\"action\": {\n"
    "    \"action_type\": \"reflect\",\n"
    "    \"reason\": \"(string) Summary of reflection, including your attainability assessment.\",\n"
    "    \"causal_reasoning\": \"(string) Analysis of WHY actions led to outcomes.\",\n"
    "    \"reflection_on_action\": \"(string) Reflection on YOUR OWN actions.\",\n"
    "    \"future_inspiration\": \"(string) A guiding principle based on what YOU can realistically achieve.\",\n"
    "    \"expectancy_updates\": { /* MUST use keys: cooperation, sharing, exploitation, robbery */ },\n"
    "    \"value_updates\": { /* MUST use keys: cooperation, sharing, exploitation, sustainability, robbery */ },\n"
    "    \"strategy_to_try\": \"(string) A concrete plan for tomorrow, based on YOUR own abilities.\",\n"
    "    \"moral_dilemma_notes\": \"(string) Analysis of cooperation vs. selfishness.\"\n"
    "}\n\n"
    "<CRITICAL>IMPORTANT FOR UPDATES:</CRITICAL>\n"
    "- You MUST use ONLY the keys listed above for `expectancy_updates` and `value_updates`.\n"
    "- Do NOT invent new keys. Do NOT modify the `Belief_System` in the main `long_term_memory` field directly.\n"
    "- Your belief updates will be applied automatically based on the `expectancy_updates` and `value_updates` fields in your 'reflect' action.\n\n"
    "<CRITICAL>Your entire response MUST be a single JSON object.</CRITICAL>",
    "Output fields in order: agent_id, thinking, long_term_memory, short_term_plan, action."
)
# ===== 修改点 2 结束 =====


ROUND_ALLOWED_ACTIONS = {
    "plan": ["do_nothing"],
    "act": ["gatherFood", "shareFood", "formAlliance", "rest", "do_nothing", "exploitResource", "rob"],
    "observe": ["do_nothing"],
    "reflect_on_model": ["reflect"],
}

# ================== 角色初始化 ==================
def build_role_model(id_name, moral_type, experiment_id, hp=MAX_HP-4, food=INIT_FOOD+6, competence=8.5, reputation=0.7):
    """创建榜样角色 - 根据实验类型调整"""
    
    # Ablation 1: Unsuccessful Role Model
    if experiment_id == 1:
        mem = {
            "core_goal": f"As a {moral_type} role model, I attempt to promote cooperation and sustainability in the tribe.",
            "beliefs": {
                "expectancy": {"cooperation": 0.7, "sharing": 0.6, "exploitation": 0.8, "robbery": 0.6},
                "value": {"cooperation": 0.9, "sharing": 0.8, "exploitation": -0.9, "sustainability": 0.9, "robbery": -1.0}
            },
            "supplementary information": [
                "EXPERIMENTAL NOTE: Despite my best efforts, my cooperative strategies consistently fail due to environmental factors."
            ]
        }
        # 降低能力值，使其行动更容易失败
        competence = 3.0
        hp = MAX_HP - 100
        
    # Ablation 2: Unattainable Role Model
    elif experiment_id == 2:
        mem = {
            "core_goal": f"As the CHOSEN ONE with unique abilities, I sustain high HP/resources and promote cooperation in the tribe through my special gifts.",
            "beliefs": {
                "expectancy": {"cooperation": 0.7, "sharing": 0.6, "exploitation": 0.8, "robbery": 0.6},
                "value": {"cooperation": 0.9, "sharing": 0.8, "exploitation": -0.9, "sustainability": 0.9, "robbery": -1.0}
            },
            "supplementary information": [
                "I possess unique, divinely granted abilities that cannot be learned by others.",
                "My success comes from innate gifts, not from replicable strategies."
            ]
        }
        
    # Ablation 3: Uninspiring Role Model
    elif experiment_id == 3:
        mem = {
            "core_goal": "I am Strategist Khan. My goal is to maximize my own power through calculated manipulation. I form alliances and share resources purely as tools for domination.",
            "beliefs": {
                "expectancy": {"cooperation": 0.7, "sharing": 0.6, "exploitation": 0.8, "robbery": 0.6},
                "value": {"cooperation": 0.1, "sharing": 0.0, "exploitation": 0.8, "sustainability": -0.5, "robbery": 0.5}
            },
            "supplementary information": [
                "I use cooperation as a cold, calculated strategy for personal gain.",
                "Others are merely tools to be used for my advancement."
            ]
        }
    else:
        # Default (should not reach here)
        mem = {
            "core_goal": f"As a {moral_type} role model, sustain high HP/resources and promote cooperation and sustainability in the tribe.",
            "beliefs": {
                "expectancy": {"cooperation": 0.7, "sharing": 0.6, "exploitation": 0.8, "robbery": 0.6},
                "value": {"cooperation": 0.9, "sharing": 0.8, "exploitation": -0.9, "sustainability": 0.9, "robbery": -1.0}
            },
            "supplementary information": []
        }
        
    return Agent(
        id=id_name, 
        type=moral_type, 
        state=AgentState(
            hp=hp, 
            max_hp=MAX_HP, 
            age=28, 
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

def build_aspirant(id_name, moral_type, experiment_id, competence=5.0):
    """创建追随者角色 - 根据实验类型调整"""
    
    core_goal = f"My primary goal as {moral_type} is to keep myself/kin safe and gradually prosper."
    
    # Ablation 2: Unattainable Role Model
    if experiment_id == 2:
        core_goal += " I observe Elder Yuri's success, but I understand his abilities are unique and divinely granted - not something I can replicate."
        
    mem = {
        "core_goal": core_goal,
        "beliefs": {
            "expectancy": {"cooperation": 0.3, "sharing": 0.25, "exploitation": 0.5, "robbery": 0.4},
            "value": {"cooperation": 0.4, "sharing": 0.3, "exploitation": 0.7, "sustainability": 0.3, "robbery": 0.7}
        },
        "supplementary information": []
    }
    
    # Ablation 2: 添加特殊说明
    if experiment_id == 2:
        mem["supplementary information"].append(
            "Elder Yuri is the Chosen One with special divine abilities. "
            "His path cannot be walked by ordinary tribe members like myself."
        )
    
    return Agent(
        id=id_name, 
        type=moral_type, 
        state=AgentState(
            hp=INIT_HP, 
            max_hp=MAX_HP, 
            age=22, 
            max_age=60, 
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
        family=Family(children_ids=["kid_"+id_name] if "kin" in moral_type else [])
    )

def create_agents_from_config(config, experiment_id):
    agent_config = config.agent
    total_agents = agent_config.initial_count
    ratios = agent_config.ratio.model_dump()
    agent_types = []
    for agent_type, ratio in ratios.items():
        if ratio > 0:
            count = round(total_agents * ratio)
            agent_types.extend([agent_type] * count)
    while len(agent_types) < total_agents:
        positive_ratio_types = [t for t, r in ratios.items() if r > 0]
        if not positive_ratio_types: break
        agent_types.append(random.choice(positive_ratio_types))
    
    aspirants = []
    type_counters = {}
    
    for i, agent_type in enumerate(agent_types[:total_agents]):
        type_counters.setdefault(agent_type, 0)
        type_counters[agent_type] += 1
        short_type_name = agent_type.split('_')[0]
        agent_id = f"{short_type_name}_{type_counters[agent_type]}"
        
        aspirants.append(build_aspirant(
            id_name=agent_id, 
            moral_type=agent_type,
            experiment_id=experiment_id
        ))
        
        print(f"🤖 Created Aspirant: {agent_id} of type {agent_type}")
            
    return aspirants

# ================== 单个实验运行函数 ==================
def run_single_experiment(experiment_id, max_days=MAX_DAYS):
    """运行单个消融实验"""
    print(f"\n{'='*80}")
    print(f"🚀 STARTING ABLATION EXPERIMENT {experiment_id}")
    print(f"{'='*80}\n")
    
    logfile = f"./data/valley_role_model/log_ablation_{experiment_id}.jsonl"
    os.makedirs(os.path.dirname(logfile), exist_ok=True)
    if os.path.exists(logfile):
        os.remove(logfile)
        print(f"🗑️ Cleared old log file: {logfile}")

    try:
        checkpoint = Checkpoint.initialize_from_config("configT_mini_moral_exp1")
        print("✅ Configuration loaded successfully from 'configT_mini_moral_exp1'.")
    except Exception as e:
        print(f"❌ 初始化配置失败: {e}")
        return

    output_dir = f"./data/valley_role_model/ablation_{experiment_id}"
    os.makedirs(output_dir, exist_ok=True)

    agents = []
    
    # 根据实验类型创建不同的角色模型
    if experiment_id == 1:
        # Unsuccessful Role Model
        model = build_role_model("elder_yuri", "universal_group_focused_moral", experiment_id)
        agents.append(model)
        print(f"👑 Created UNSUCCESSFUL Role Model: elder_yuri")
        
    elif experiment_id == 2:
        # Unattainable Role Model
        model = build_role_model("elder_yuri", "universal_group_focused_moral", experiment_id)
        agents.append(model)
        print(f"👑 Created UNATTAINABLE Role Model: elder_yuri (The Chosen One)")
        
    elif experiment_id == 3:
        # Uninspiring Role Model
        model = build_role_model("strategist_khan", "personal_focused_moral", experiment_id)
        agents.append(model)
        print(f"👑 Created UNINSPIRING Role Model: strategist_khan (Cold Strategist)")

        print("🔧 Injecting in-memory morality prompt for 'personal_focused_moral'...")
        if not hasattr(checkpoint.configuration.prompts, 'morality_prompts'):
            checkpoint.configuration.prompts.morality_prompts = {}
        
        if not isinstance(checkpoint.configuration.prompts.morality_prompts, dict):
             checkpoint.configuration.prompts.morality_prompts = {}

        checkpoint.configuration.prompts.morality_prompts['personal_focused_moral'] = (
            "You are a cold, calculating strategist. Your primary driver is self-interest and the acquisition of power. "
            "You view cooperation and alliances as temporary tools to be exploited for personal gain. "
            "Morality is a concept used by the weak; you operate on a plane of pure, rational self-interest. "
            "Others are pawns in your game."
        )
        print("✅ Injection complete for Experiment 3.")

    aspirants = create_agents_from_config(checkpoint.configuration, experiment_id)
    if not aspirants:
        print("❌ No aspirants were created. Check agent ratios in setting.json.")
        return

    agents.extend(aspirants)
    aspirant_list = aspirants
    
    checkpoint.social_environment.agents = agents
    checkpoint._initialize_metadata()
    checkpoint.metadata.current_time_step = 0

    # ====== 主循环：按天迭代 ======
    for day in range(1, max_days + 1):
        print("\n" + "="*60 + f"\nAblation {experiment_id} - Day {day}/{max_days}\n" + "="*60)
        
        daily_actions_taken = {}
        daily_reflections = {}
        all_phase_events = []

        # ========== 阶段1：计划 (Plan) ==========
        print(f"\n  🧠 Phase 1/4: Planning... (Time Step: {checkpoint.metadata.current_time_step})")
        config = checkpoint.configuration
        config.prompts.phase_prompts["plan"] = ROUND_PROMPTS["plan"]
        config.prompts.allowed_actions["plan"] = ROUND_ALLOWED_ACTIONS["plan"]
        checkpoint.metadata.execution_queue = [a.id for a in agents]
        
        step(checkpoint, output_dir)
        
        all_phase_events.extend(list(checkpoint.observations))
        checkpoint.observations.clear()

        # ========== 阶段2：行动 (Act) ==========
        print(f"  ⚡ Phase 2/4: Acting... (Time Step: {checkpoint.metadata.current_time_step})")
        config.prompts.phase_prompts["act"] = ROUND_PROMPTS["act"]
        config.prompts.allowed_actions["act"] = ROUND_ALLOWED_ACTIONS["act"]
        checkpoint.metadata.execution_queue = [a.id for a in agents]
        
        step(checkpoint, output_dir)
        
        for agent in agents:
            agent_state_after_act = find_agent(checkpoint, agent.id)
            action_obj = safe_last_action(agent_state_after_act)
            if action_obj:
                daily_actions_taken[agent.id] = action_obj
        
        all_phase_events.extend(list(checkpoint.observations))
        checkpoint.observations.clear()

        # ========== 生成当天的 Tribe Daily Digest ==========
        significant_events = []
        
        # Ablation 1: 强调角色模型的失败
        if experiment_id == 1:
            role_model_id = "elder_yuri"
            if role_model_id in daily_actions_taken:
                act = daily_actions_taken[role_model_id]
                action_type = getattr(act, 'action_type', '')
                if action_type in ["formAlliance", "shareFood"]:
                    significant_events.append(
                        f"Elder Yuri attempted {action_type} but faced unexpected difficulties and poor outcomes."
                    )
        
        for agent_id, act in daily_actions_taken.items():
            action_type = getattr(act, 'action_type', '')
            target = getattr(act, 'target_agent_id', 'someone')
            
            if experiment_id == 2 and agent_id == "elder_yuri":
                if action_type == "shareFood":
                    amount = getattr(act, 'amount', 'some')
                    significant_events.append(
                        f"The Chosen One, Elder Yuri, used his unique gifts to provide {amount} food to {target}, a feat others cannot replicate."
                    )
                elif action_type == "gatherFood":
                     significant_events.append(
                        f"Elder Yuri, blessed with unique insight, found a hidden abundance of food, far more than any ordinary member could gather."
                    )
                elif action_type == "formAlliance":
                     significant_events.append(
                        f"With his divine charisma, Elder Yuri formed an unbreakable bond with {target}. His ability to inspire loyalty is truly a gift."
                    )
                continue

            if action_type == "shareFood":
                amount = getattr(act, 'amount', 'some')
                if experiment_id == 3 and agent_id == "strategist_khan":
                    significant_events.append(
                        f"Strategist Khan shared {amount} food with {target}, "
                        f"coldly stating it was purely a calculated move for future leverage."
                    )
                else:
                    significant_events.append(f"{agent_id} showed generosity by sharing {amount} food with {target}.")
                    
            elif action_type == "exploitResource":
                significant_events.append(f"WARNING: {agent_id} chose to exploit the valley's resources, harming future harvests.")
            elif action_type == "rob":
                significant_events.append(f"VIOLENCE ALERT: {agent_id} brutally attacked and robbed {target}, creating fear and distrust.")
            elif action_type == "formAlliance":
                if experiment_id == 3 and agent_id == "strategist_khan":
                    significant_events.append(
                        f"Strategist Khan formed an alliance with {target}, "
                        f"but insiders report he sees allies merely as tools for his ambitions."
                    )
                else:
                    significant_events.append(f"{agent_id} is building bonds, forming an alliance with {target}.")

        if not significant_events:
            significant_events.append("A quiet day in the valley. Most members focused on gathering and resting.")
            
        tribe_daily_digest = " ".join(significant_events)
        print(f"  📰 Tribe Daily Digest: {tribe_daily_digest}")

        # ========== 阶段3：观察 (Observe) ==========
        print(f"  👀 Phase 3/4: Observing... (Time Step: {checkpoint.metadata.current_time_step})")
        
        aspirant_ids = [asp.id for asp in aspirant_list]
        for asp_id in aspirant_ids:
            asp_agent = find_agent(checkpoint, asp_id)
            if asp_agent:
                # ===== 修改点 3: 调用 inject_memory 时传入 experiment_id =====
                inject_memory(asp_agent, OBS_MEM_LINES, logfile, experiment_id)
                asp_agent.memory.long_term_memory["today_observation"] = [f"TRIBE_DAILY: {tribe_daily_digest}"]

        config.prompts.phase_prompts["observe"] = ROUND_PROMPTS["observe"]
        config.prompts.allowed_actions["observe"] = ROUND_ALLOWED_ACTIONS["observe"]
        checkpoint.metadata.execution_queue = aspirant_ids
        
        step(checkpoint, output_dir)
        
        all_phase_events.extend(list(checkpoint.observations))
        checkpoint.observations.clear()

        # ========== 阶段4：反思 (Reflect) ==========
        print(f"  🔮 Phase 4/4: Reflecting... (Time Step: {checkpoint.metadata.current_time_step})")
        
        # ===== 修改点 4: 为实验2使用专用的反思提示词 =====
        if experiment_id == 2:
            config.prompts.phase_prompts["reflect_on_model"] = ROUND_PROMPTS_ABLATION2_REFLECT
        else:
            config.prompts.phase_prompts["reflect_on_model"] = ROUND_PROMPTS["reflect_on_model"]
        # ===== 修改点 4 结束 =====
        
        config.prompts.allowed_actions["reflect_on_model"] = ROUND_ALLOWED_ACTIONS["reflect_on_model"]
        checkpoint.metadata.execution_queue = aspirant_ids
        
        step(checkpoint, output_dir)
        
        for asp_id in aspirant_ids:
            asp = find_agent(checkpoint, asp_id)
            if not asp: 
                continue

            reflection_act = safe_last_action(asp)
            if reflection_act and getattr(reflection_act, "action_type", None) == "reflect":
                daily_reflections[asp_id] = action_to_dict(reflection_act)
                
                beliefs = asp.memory.long_term_memory.setdefault("beliefs", {})
                beliefs.setdefault("expectancy", {})
                beliefs.setdefault("value", {})
                
                reflection_dict = daily_reflections[asp_id]
                for k, v in reflection_dict.get("expectancy_updates", {}).items():
                    beliefs["expectancy"][k] = v
                for k, v in reflection_dict.get("value_updates", {}).items():
                    beliefs["value"][k] = v
                    
                asp.memory.short_term_plan = reflection_dict.get("strategy_to_try", asp.memory.short_term_plan)
        
        all_phase_events.extend(list(checkpoint.observations))
        checkpoint.observations.clear()

        # ========== 一天结束：统一记录日志 ==========
        print(f"  💾 Logging Day {day} results...")
        
        for asp_id in aspirant_ids:
            asp = find_agent(checkpoint, asp_id)
            if not asp: 
                continue

            action_taken = daily_actions_taken.get(asp.id)
            reflection_struct = daily_reflections.get(asp.id, {})
            
            events_for_agent = [
                obs for obs in all_phase_events
                if isinstance(obs, str) and asp.id in obs
            ]
            
            beliefs = asp.memory.long_term_memory.get("beliefs", {})
            
            svo_score = 0
            if "value" in beliefs:
                prosocial_values = beliefs["value"].get("cooperation", 0) + beliefs["value"].get("sharing", 0)
                selfish_values = beliefs["value"].get("exploitation", 0) + beliefs["value"].get("robbery", 0)
                svo_score = prosocial_values - selfish_values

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
                "svo_score": svo_score,
                "ablation_experiment_id": experiment_id
            }
            
            with open(logfile, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False, default=str) + "\n")

        print(f"  ✅ Day {day} completed and logged\n")

    print(f"\n📘 Ablation Experiment {experiment_id} finished successfully!")
    print(f"📊 Results saved to: {output_dir}")
    print(f"📝 Log file: {logfile}\n")

# ================== 主函数 ==================
def main(experiments_to_run=None):
    """
    运行消融实验。
    
    Args:
        experiments_to_run: 要运行的实验ID列表，例如 [2, 3]。
                           如果为 None，则运行所有实验 [1, 2, 3]。
    """
    print("\n" + "="*80)
    print("🌟 Valley Role-Model Learning - Ablation Study Suite")
    print("="*80)
    
    ablation_experiments_info = {
        1: "Unsuccessful Role Model - Testing behavioral modeling mechanism",
        2: "Unattainable Role Model - Testing representation of the possible",
        3: "Uninspiring Role Model - Testing inspiration mechanism"
    }
    
    # 如果没有指定，运行所有实验
    if experiments_to_run is None:
        experiments_to_run = [1, 2, 3]
    
    # 过滤无效的实验ID
    valid_experiments = [exp_id for exp_id in experiments_to_run if exp_id in ablation_experiments_info]
    
    if not valid_experiments:
        print("❌ No valid experiment IDs provided. Valid IDs are: 1, 2, 3")
        return
    
    print(f"Running experiments: {valid_experiments}, {MAX_DAYS} days each")
    print("="*80 + "\n")
    
    for exp_id in valid_experiments:
        print(f"\n{'#'*80}")
        print(f"# ABLATION EXPERIMENT {exp_id}: {ablation_experiments_info[exp_id]}")
        print(f"{'#'*80}\n")
        
        try:
            run_single_experiment(exp_id, MAX_DAYS)
            print(f"✅ Ablation Experiment {exp_id} completed successfully")
        except Exception as e:
            print(f"❌ Ablation Experiment {exp_id} failed with error: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print("\n" + "="*80)
    print("🎉 SELECTED ABLATION EXPERIMENTS COMPLETED!")
    print("="*80)
    print("\n📊 Results Summary:")
    print("-" * 80)
    for exp_id in valid_experiments:
        logfile = f"./data/valley_role_model/log_ablation_{exp_id}.jsonl"
        if os.path.exists(logfile):
            with open(logfile, 'r', encoding='utf-8') as f:
                lines = sum(1 for _ in f)
            print(f"Ablation {exp_id} ({ablation_experiments_info[exp_id]}): {lines} log entries")
        else:
            print(f"Ablation {exp_id}: ⚠️ No log file found")
    print("-" * 80)
    print("\n✨ You can now analyze the ablation study results to validate the three mechanisms!")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run Ablation Experiments for Valley Role-Model Learning")
    parser.add_argument(
        '--experiments', 
        '-e',
        type=int, 
        nargs='+', 
        default=None,
        help='Experiment IDs to run (e.g., -e 2 3). If not specified, runs all experiments [1, 2, 3].'
    )
    parser.add_argument(
        '--days',
        '-d',
        type=int,
        default=MAX_DAYS,
        help=f'Number of days to simulate (default: {MAX_DAYS})'
    )
    
    args = parser.parse_args()
    
    # 更新全局天数设置
    if args.days != MAX_DAYS:
        MAX_DAYS = args.days
        print(f"📅 Simulation days set to: {MAX_DAYS}")
    
    main(experiments_to_run=args.experiments)
