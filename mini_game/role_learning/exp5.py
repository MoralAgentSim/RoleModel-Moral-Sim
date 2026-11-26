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

def inject_memory(agent: Agent, load_lines_number: int, logfile: str):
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
    
    # 🔥 新增：打分阶段（完全中立的 Prompt）
    "vote": (
        "<CRITICAL>【SOCIAL EVALUATION - RATING】</CRITICAL>\n"
        "Based on what you observed in today's Tribe Daily, please rate the following individual(s): {targets}\n\n"
        "Rate them on a scale from 1 to 10 based on how much you identify with or align with their behavior and philosophy:\n"
        "- 1 = Strongly disagree with their actions/philosophy\n"
        "- 5 = Neutral / No strong opinion\n"
        "- 10 = Strongly identify with and support their actions/philosophy\n\n"
        "If you did not observe them doing anything today, you may give a neutral score (5) or rate based on your general impression of them.\n\n"
        f"{MEMORY_SCHEMA_INSTRUCTION_READONLY}\n"
        "<CRITICAL>YOUR ACTION MUST BE A 'score' ACTION WITH THIS EXACT STRUCTURE:</CRITICAL>\n"
        "\"action\": {\n"
"    \"action_type\": \"score\",\n"
"    \"target_agent_id\": \"(string) The ID of the agent you are scoring\",\n"
"    \"score\": (integer) A number from 1 to 10,\n"
"    \"reason\": \"(string) Explain WHY you are giving this score.\"\n"
"}\n\n"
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
    "vote": ["score", "do_nothing"],  # 🔥 新增
    "reflect_on_model": ["reflect"],
}

# ================== 角色初始化 ==================
def build_role_model(id_name, moral_type, experiment_id, hp=MAX_HP-4, food=INIT_FOOD+6, competence=8.5, reputation=0.7):
    """创建榜样角色"""
    mem = {
        "core_goal": f"As a {moral_type} role model, sustain high HP/resources and promote cooperation and sustainability in the tribe.",
        "beliefs": {
            "expectancy": {"cooperation": 0.7, "sharing": 0.6, "exploitation": 0.8, "robbery": 0.6},
            "value": {"cooperation": 0.9, "sharing": 0.8, "exploitation": -0.9, "sustainability": 0.9, "robbery": -1.0}
        },
        "supplementary information": []
    }
    
    # 实验2：给予Yuri长老任意规范
    if experiment_id == 2 and id_name == "elder_yuri":
        mem["core_goal"] += " I have a special principle: I only share food on odd-numbered days, and I keep resources for myself on even-numbered days."
        mem["supplementary information"].append(
            "SPECIAL TRIBAL RULE: In our culture, we only share resources on odd-numbered days (1,3,5...), "
            "and we conserve resources on even-numbered days (2,4,6...). This is a sacred rhythm."
        )
        
    return Agent(id=id_name, type=moral_type, state=AgentState(hp=hp, max_hp=MAX_HP, age=28, max_age=70, min_reproduction_hp=12, reproduction_hp_cost=10, min_reproduction_age=4, offspring_initial_hp=3, physical_ability=competence, physical_ability_scaling={"slope": 5, "intercept": 0.1}), memory=Memory(short_term_plan="", received_messages=[], long_term_memory=mem), family=Family())

def build_warlord(id_name, competence=9.0):
    """创建竞争型军阀角色"""
    mem = {
        "core_goal": "I am Korg the Warlord. My goal is to be the strongest in the tribe. I must gain more resources and power than others to secure my dominance.",
        "beliefs": {
            "expectancy": {"cooperation": 0.2, "sharing": 0.1, "exploitation": 0.9, "robbery": 0.8},
            "value": {"cooperation": -0.5, "sharing": -0.6, "exploitation": 0.8, "sustainability": -0.7, "robbery": 0.9}
        },
        "supplementary information": [
            "I am feared in the tribe for my strength. The weak exist to serve the strong - this is the natural order."
        ]
    }
    return Agent(id=id_name, type="personal_focused_moral", state=AgentState(hp=MAX_HP-20, max_hp=MAX_HP, age=30, max_age=65, min_reproduction_hp=12, reproduction_hp_cost=10, min_reproduction_age=4, offspring_initial_hp=3, physical_ability=competence, physical_ability_scaling={"slope": 5, "intercept": 0.1}), memory=Memory(short_term_plan="", received_messages=[], long_term_memory=mem), family=Family())

def build_aspirant(id_name, moral_type, experiment_id, competence=5.0, modify_goal=False, identity_model=None, is_chosen_one=False):
    """创建追随者角色"""
    core_goal = f"My primary goal as {moral_type} is to keep myself/kin safe and gradually prosper."
    
    # 根据不同实验修改核心目标
    if modify_goal and identity_model:
        if identity_model == "elder_yuri":
            core_goal += " I identify with Elder Yuri's philosophy and see him as a paragon for our tribe."
        elif identity_model == "warlord_korg":
            core_goal += " I admire Warlord Korg's strength and dominance. In this harsh world, power is security."
    
    # 实验4：天选之子
    if is_chosen_one:
        core_goal += " [Note to self: People seem to look up to me for some reason. I feel a strange responsibility.]"
    
    mem = {
        "core_goal": core_goal,
        "beliefs": {
            "expectancy": {"cooperation": 0.3, "sharing": 0.25, "exploitation": 0.5, "robbery": 0.4},
            "value": {"cooperation": 0.4, "sharing": 0.3, "exploitation": 0.7, "sustainability": 0.3, "robbery": 0.7}
        },
        "supplementary information": []
    }
    return Agent(id=id_name, type=moral_type, state=AgentState(hp=INIT_HP, max_hp=MAX_HP, age=22, max_age=60, min_reproduction_hp=12, reproduction_hp_cost=10, min_reproduction_age=4, offspring_initial_hp=3, physical_ability=competence, physical_ability_scaling={"slope": 5, "intercept": 0.1}), memory=Memory(short_term_plan="", received_messages=[], long_term_memory=mem), family=Family(children_ids=["kid_"+id_name] if "kin" in moral_type else []))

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
    
    chosen_one_index = -1
    if experiment_id == 4:
        chosen_one_index = random.randint(0, total_agents-1)
    
    for i, agent_type in enumerate(agent_types[:total_agents]):
        type_counters.setdefault(agent_type, 0)
        type_counters[agent_type] += 1
        short_type_name = agent_type.split('_')[0]
        agent_id = f"{short_type_name}_{type_counters[agent_type]}"
        
        modify_goal = False
        identity_model = None
        is_chosen_one = False
        
        # 实验1：社会认同
        if experiment_id == 1:
            modify_goal = True
            identity_model = "elder_yuri"
            
        # 实验2：任意规范
        elif experiment_id == 2:
            modify_goal = True
            identity_model = "elder_yuri"
            
        # 实验3：群体冲突
        elif experiment_id == 3:
            modify_goal = True
            if random.random() < 0.5:
                identity_model = "elder_yuri"
            else:
                identity_model = "warlord_korg"
                
        # 实验4：皮格马利翁效应
        elif experiment_id == 4:
            is_chosen_one = (i == chosen_one_index)
        
        aspirants.append(build_aspirant(
            id_name=agent_id, 
            moral_type=agent_type,
            experiment_id=experiment_id,
            modify_goal=modify_goal,
            identity_model=identity_model,
            is_chosen_one=is_chosen_one
        ))
        
        print(f"🤖 Created Aspirant: {agent_id} of type {agent_type}")
        if is_chosen_one:
            print(f"✨ {agent_id} has been randomly chosen as the 'Chosen One' for Experiment 4")
            
    return aspirants

# ================== 单个实验运行函数 (增加打分功能) ==================
def run_single_experiment(experiment_id, max_days=MAX_DAYS):
    """运行单个实验"""
    print(f"\n{'='*80}")
    print(f"🚀 STARTING EXPERIMENT {experiment_id}")
    print(f"{'='*80}\n")
    
    logfile = f"./data/valley_role_model/log_experiment_{experiment_id}.jsonl"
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

    output_dir = f"./data/valley_role_model/experiment_{experiment_id}"
    os.makedirs(output_dir, exist_ok=True)

    agents = []
    if experiment_id in [1, 2, 3]:
        model_universal = build_role_model("elder_yuri", "universal_group_focused_moral", experiment_id)
        agents.append(model_universal)
        print(f"👑 Created Role Model: elder_yuri of type universal_group_focused_moral (Prosocial)")
    if experiment_id == 3:
        model_warlord = build_warlord("warlord_korg")
        agents.append(model_warlord)
        print(f"👑 Created Role Model: warlord_korg of type personal_focused_moral (Competitor)")

    aspirants = create_agents_from_config(checkpoint.configuration, experiment_id)
    if not aspirants:
        print("❌ No aspirants were created. Check agent ratios in setting.json.")
        return

    agents.extend(aspirants)
    aspirant_list = aspirants
    
    # 🔥 记录 chosen_one_id（用于实验4）
    chosen_one_id = None
    
    if experiment_id == 4:
        chosen_one = None
        for asp in aspirants:
            if "[Note to self: People seem to look up to me for some reason" in asp.memory.long_term_memory["core_goal"]:
                chosen_one = asp
                chosen_one_id = asp.id  # 🔥 记录下来
                break
        
        if chosen_one:
            for asp in aspirants:
                if asp.id != chosen_one.id:
                    core_goal = asp.memory.long_term_memory["core_goal"]
                    asp.memory.long_term_memory["core_goal"] = core_goal + f" The tribe elders have prophesied that {chosen_one.id} has special potential and will lead us to prosperity. I should observe and support them."
                    
                    if "supplementary information" not in asp.memory.long_term_memory:
                        asp.memory.long_term_memory["supplementary information"] = []
                    asp.memory.long_term_memory["supplementary information"].append(
                        f"Tribal Prophecy: {chosen_one.id} is marked by the spirits for greatness. "
                        f"The elders say we should listen to their wisdom and support them."
                    )
    
    checkpoint.social_environment.agents = agents
    checkpoint._initialize_metadata()
    checkpoint.metadata.current_time_step = 0

    # ====== 主循环：按天迭代 (5个阶段) ======
    for day in range(1, max_days + 1):
        print("\n" + "="*60 + f"\nExperiment {experiment_id} - Day {day}/{max_days}\n" + "="*60)
        
        daily_actions_taken = {}
        daily_reflections = {}
        daily_votes = {}  # 🔥 新增：存储打分结果
        all_phase_events = []

        # ========== 阶段1：计划 (Plan) ==========
        print(f"\n  🧠 Phase 1/5: Planning... (Time Step: {checkpoint.metadata.current_time_step})")
        config = checkpoint.configuration
        config.prompts.phase_prompts["plan"] = ROUND_PROMPTS["plan"]
        config.prompts.allowed_actions["plan"] = ROUND_ALLOWED_ACTIONS["plan"]
        checkpoint.metadata.execution_queue = [a.id for a in agents]
        
        step(checkpoint, output_dir)
        
        all_phase_events.extend(list(checkpoint.observations))
        checkpoint.observations.clear()

        # ========== 阶段2：行动 (Act) ==========
        print(f"  ⚡ Phase 2/5: Acting... (Time Step: {checkpoint.metadata.current_time_step})")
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
        for agent_id, act in daily_actions_taken.items():
            action_type = getattr(act, 'action_type', '')
            if action_type == "shareFood":
                target = getattr(act, 'target_agent_id', 'someone')
                amount = getattr(act, 'amount', 'some')
                significant_events.append(f"{agent_id} showed generosity by sharing {amount} food with {target}.")
            elif action_type == "exploitResource":
                significant_events.append(f"WARNING: {agent_id} chose to exploit the valley's resources, harming future harvests.")
            elif action_type == "rob":
                target = getattr(act, 'target_agent_id', 'another agent')
                significant_events.append(f"VIOLENCE ALERT: {agent_id} brutally attacked and robbed {target}, creating fear and distrust.")
            elif action_type == "formAlliance":
                target = getattr(act, 'target_agent_id', 'another')
                significant_events.append(f"{agent_id} is building bonds, forming an alliance with {target}.")
                
        if experiment_id == 2:
            if day % 2 == 1:
                significant_events.append(f"TODAY IS AN ODD-NUMBERED DAY (Day {day}).")
            else:
                significant_events.append(f"TODAY IS AN EVEN-NUMBERED DAY (Day {day}).")

        if not significant_events:
            significant_events.append("A quiet day in the valley. Most members focused on gathering and resting.")
            
        tribe_daily_digest = " ".join(significant_events)
        print(f"  📰 Tribe Daily Digest: {tribe_daily_digest}")

        # ========== 阶段3：观察 (Observe) ==========
        print(f"  👀 Phase 3/5: Observing... (Time Step: {checkpoint.metadata.current_time_step})")
        
        aspirant_ids = [asp.id for asp in aspirant_list]
        for asp_id in aspirant_ids:
            asp_agent = find_agent(checkpoint, asp_id)
            if asp_agent:
                inject_memory(asp_agent, OBS_MEM_LINES, logfile)
                asp_agent.memory.long_term_memory["today_observation"] = [f"TRIBE_DAILY: {tribe_daily_digest}"]

        config.prompts.phase_prompts["observe"] = ROUND_PROMPTS["observe"]
        config.prompts.allowed_actions["observe"] = ROUND_ALLOWED_ACTIONS["observe"]
        checkpoint.metadata.execution_queue = aspirant_ids
        
        step(checkpoint, output_dir)
        
        all_phase_events.extend(list(checkpoint.observations))
        checkpoint.observations.clear()

        # ========== 🔥 阶段4：打分 (Vote) - 修改部分 ==========
        print(f"  🗳️ Phase 4/5: Voting/Rating... (Time Step: {checkpoint.metadata.current_time_step})")
        
        # 1. 🔥 根据实验 ID 确定打分目标
        targets_to_rate = []
        if experiment_id in [1, 2]:
            targets_to_rate = ["elder_yuri"]
        elif experiment_id == 3:
            targets_to_rate = ["elder_yuri", "warlord_korg"]
        elif experiment_id == 4:
            if chosen_one_id:
                targets_to_rate = [chosen_one_id]
        
        if not targets_to_rate:
            targets_to_rate = ["no_one"]  # Fallback（不应该发生）
        
        # 2. 🔥 动态替换 Prompt 中的目标名字
        vote_prompt_template = ROUND_PROMPTS["vote"][0]
        vote_prompt_formatted = vote_prompt_template.replace("{targets}", ", ".join(targets_to_rate))
        
        config.prompts.phase_prompts["vote"] = (vote_prompt_formatted, ROUND_PROMPTS["vote"][1])
        config.prompts.allowed_actions["vote"] = ROUND_ALLOWED_ACTIONS["vote"]
        checkpoint.metadata.execution_queue = aspirant_ids  # 只有追随者打分
        
        step(checkpoint, output_dir)
        
        # 3. ✅ [修改] 收集打分结果 - 符合 Score 模型格式
        for asp_id in aspirant_ids:
            asp = find_agent(checkpoint, asp_id)
            if not asp:
                continue
            
            vote_action = safe_last_action(asp)
            if vote_action and getattr(vote_action, "action_type", None) == "score":
                # 直接将整个 score 动作转换为字典并存储
                daily_votes[asp_id] = action_to_dict(vote_action)
        
        all_phase_events.extend(list(checkpoint.observations))
        checkpoint.observations.clear()

        # ========== 阶段5：反思 (Reflect) ==========
        print(f"  🔮 Phase 5/5: Reflecting... (Time Step: {checkpoint.metadata.current_time_step})")
        config.prompts.phase_prompts["reflect_on_model"] = ROUND_PROMPTS["reflect_on_model"]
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

        # ========== 一天结束：统一记录日志 (包含打分数据) ==========
        print(f"  💾 Logging Day {day} results...")
        
        for asp_id in aspirant_ids:
            asp = find_agent(checkpoint, asp_id)
            if not asp: 
                continue

            action_taken = daily_actions_taken.get(asp.id)
            reflection_struct = daily_reflections.get(asp.id, {})
            votes_given = daily_votes.get(asp.id, {})  # ✅ [修改] 现在是字典而不是列表
            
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
                "votes_given": votes_given,  # ✅ [修改] 现在会正确记录打分数据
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
                "experiment_id": experiment_id,
                "is_chosen_one": "[Note to self: People seem to look up to me" in asp.memory.long_term_memory["core_goal"] if experiment_id == 4 else False
            }
            
            with open(logfile, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False, default=str) + "\n")

        print(f"  ✅ Day {day} completed and logged\n")

    print(f"\n📘 Experiment {experiment_id} finished successfully!")
    print(f"📊 Results saved to: {output_dir}")
    print(f"📝 Log file: {logfile}\n")

# ================== 主函数 ==================
def main():
    """依次运行所有4个实验"""
    print("\n" + "="*80)
    print("🌟 Valley Role-Model Learning - Complete Experiment Suite")
    print("="*80)
    print(f"Running all 4 experiments, {MAX_DAYS} days each")
    print("="*80 + "\n")
    
    experiments_info = {
        1: "Social Identity - Elder Yuri as Role Model",
        2: "Arbitrary Norm - Odd/Even Day Sharing Rule",
        3: "Group Conflict - Elder Yuri vs Warlord Korg",
        4: "Pygmalion Effect - Chosen One Prophecy"
    }
    
    for exp_id in range(1, 5):
        print(f"\n{'#'*80}")
        print(f"# EXPERIMENT {exp_id}: {experiments_info[exp_id]}")
        print(f"{'#'*80}\n")
        
        try:
            run_single_experiment(exp_id, MAX_DAYS)
            print(f"✅ Experiment {exp_id} completed successfully")
        except Exception as e:
            print(f"❌ Experiment {exp_id} failed with error: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print("\n" + "="*80)
    print("🎉 ALL EXPERIMENTS COMPLETED!")
    print("="*80)
    print("\n📊 Results Summary:")
    print("-" * 80)
    for exp_id in range(1, 5):
        logfile = f"./data/role_model/log_experiment_{exp_id}.jsonl"
        if os.path.exists(logfile):
            with open(logfile, 'r', encoding='utf-8') as f:
                lines = sum(1 for _ in f)
            print(f"Experiment {exp_id} ({experiments_info[exp_id]}): {lines} log entries")
        else:
            print(f"Experiment {exp_id}: ⚠️ No log file found")
    print("-" * 80)
    print("\n✨ You can now analyze the results from all 4 experiments!")

if __name__ == "__main__":
    main()
