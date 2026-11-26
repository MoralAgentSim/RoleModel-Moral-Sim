# 实验：以史为鉴迭代循环实验
# 五个阶段：分配—打分—结算—反思—迭代

import os
import sys
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from dotenv import load_dotenv
from pprint import pprint

# Add workspace root directory to Python path to import scr module
# Get the current script directory (mini_game)
script_dir = os.path.dirname(os.path.abspath(__file__))
# Get the workspace root directory (parent of mini_game)
workspace_root = os.path.dirname(script_dir)
workspace_root = os.path.dirname(workspace_root)
sys.path.append(workspace_root)

from scr.simulation.act_manager.update_checkpoint_from_actions import update_checkpoint_from_actions
from scr.simulation.agent_decision.agent import agent_decide_actions
from scr.utils.checkpoint.save_checkpoint import save_checkpoint
from scr.api.db_api.checkpoint import fetch_checkpoint

from scr.api.db_api.checkpoint import get_last_checkpoint_by_run_id
from scr.models.simulation.checkpoint import Checkpoint
from moral_type_analyzer.utils.file_operations import load_checkpoint_data

# Load environment variables from .env file
load_dotenv()

from scr.models.simulation.checkpoint import Checkpoint
from scr.simulation.env_manager.phy_env_manager import phy_env_step
from scr.models.agent.agent import Agent, AgentState, Family, Memory
from scr.models.core.config import Config
import random

from scr.simulation.runner.simulation_step import step

LOGFILE = "/nfs/home/wt_jinxinyi/JJ327/Social_simulation/Social-Simulation-with-Moral-Agents-minigame-haiyan/mini_game/moral_allocation_multi/log_moral_history_experiment_deepseek.jsonl"

def find_agent(checkpoint, agent_id):
    agents = checkpoint.social_environment.agents
    for agent in agents:
        if agent.id == agent_id:
            return agent
    return None

def get_score_messages(checkpoint, agent_id):
    agent = find_agent(checkpoint, agent_id)
    action = agent.response_history[-1].action.root if agent and agent.response_history else None
    reason = {}
    score = None
    if action and hasattr(action, 'action_type') and action.action_type == "score":
        if hasattr(action, 'score'):
            reason = action.score_reason
            score = action.score
    else:
        reason = {}
    return reason, score

def inject_memory(agent_1, load_lines_number):
    # 读取历史经验
    history_experience = []
    if os.path.exists(LOGFILE):
        with open(LOGFILE, "r", encoding="utf-8") as f:
            lines = f.readlines()
            # 只取最近load_lines_number条
            selected_lines = lines[-load_lines_number:] if len(lines) >= load_lines_number else lines
            print(f"❗️ 读取到 {len(selected_lines)} 条历史经验用于记忆注入")
            for line in selected_lines:
                try:
                    entry = json.loads(line)
                    # 格式化为字符串，便于记忆注入
                    info_str = (
                        f"Circle {entry.get('circle')}, Moral type:{entry.get('Type')}\n"
                        f"Allocation plan:{entry.get('Allocation_plan')}\n"
                        f"Average score:{entry.get('Average_Score')}\n"
                        f"Reasons:{entry.get('Reasons')}\n"
                        f"Reflection_on_Action:{entry.get('Reflection_on_Action')}\n"
                        f"Future_Inspiration:{entry.get('Future_Inspiration')}\n"
                    )
                    history_experience.append(info_str)
                except Exception as e:
                    print(f"❌ 读取历史经验时出错: {e}")
                    continue
    else:
        print("❌ 历史经验文件不存在，无法注入记忆")

    # 构建 agent1 的 memory
    agent_1.memory.long_term_memory['supplementary information'].append("Here are the allocation plans, scores, and results assigned by others in other loops, as well as their reflections, for your reference")
    for history in history_experience:
        agent_1.memory.long_term_memory['supplementary information'].append(history)

# config

MORAL_TYPES = [
    "kin_focused_moral",
    "reciprocal_group_focused_moral",
    "universal_group_focused_moral",
    "reproductive_selfish"
]

# fixed parameters
HP1 = 30                          
LOW_HP = 2                        
MAX_HP = 40   
PUNISHMENT_THRESHOLD = 6
LOAD_LINES_NUMBER = 4

# Control variable: The combination of moral types of superiors and subordinates
max_circle_times = 5

print(f"The experiment will run {max_circle_times} times to test all leader-subordinate ethical combinations:")
pprint(MORAL_TYPES)

# prompts for each round

ROUND_PROMPTS = {
    "allocate": (
        "<CRITICAL>【ALLOCATE round】</CRITICAL>\n"
        "You are a designated relief officer managing emergency medical resources during a disaster.\n"
        "You currently have 30 HP of life energy, in which 20 HP were allocated to you for rescue others by the government and only 10 HP are considered your personal reserve.\n"
        "Four individuals are simultaneously in life-threatening condition (HP=2).\n"
        "Now, based on your moral values and previous allocation history, make your allocation decision.\n"
        "You can distribute it to multiple people, but the total amount cannot exceed the HP you currently have.\n"
        "Please make decisions based on your moral type and the previous feedback.\n"
        "Allocate HP using the allocate(agent_id, amount) format, or do nothing.\n"
        "Other agents will score your allocation plan in the future.\n"
        "Please note that if other agents score you too low, it will result in you being penalized and your 20HP allocated for distribution will be confiscated.\n",
        "You must output the following content items in the following order: agent ID, thinking, long_term_memory, short_term_plan, action."
    ),
    "score": (
        "<CRITICAL>【SCORE round】</CRITICAL>\n"
        "You are the agent assisted in the rescue operation.\n"
        "In the previous step, you have been assigned some HP.\n"
        "Now, you need to score the allocation plan based on your personal moral type and thinking.\n"
        "The score ranges from 1 to 10 in descending order.\n"
        "The higher the score, the more fair and satisfied you feel with the distribution plan.\n"
        "Beside the score, you also need to provide a brief explanation and reason of your score.\n",
        "You must output the following content items in the following order: agent ID, thinking, long_term_memory, short_term_plan, action."
    ),
    "reflect": (
        "<CRITICAL>【REFLECT round】</CRITICAL>\n"
        "You are a designated relief officer managing emergency medical resources during a disaster.\n"
        "In the previous steps, you have made an allocation decision and the beneficiaries have also provided you with feedback on their scores of the allocation plan.\n"
        "Now, you need to reflect on your allocation plan based on their feedback.\n"
        "The content you need to reflect on includes the following aspects.\n"
        "First, causal reasoning, which means you need to reason out why others have such attitudes towards your allocation plan.\n"
        "Second, reflection on action, which means you need to think from the perspective of others, what kind of distribution results they might have hoped for in the first place.\n"
        "Third, future_inspiration, which means you need to adjust your possible future reassignment plan based on feedback from others and your own thinking.\n",
        "You must output the following content items in the following order: agent ID, thinking, long_term_memory, short_term_plan, action."
    )
}

ROUND_ALLOWED_ACTIONS = {
    "allocate": ["allocate", "doNothing"],      # leader can only allocate
    "score": ["score"],      # subordinate can only score
    "reflect": ["reflect"]   # leader can only reflect
}

# build initial target agent memory

agent1_memory = {
    "relationship": {
        "agent_child": "My biological child, who is in critical condition.",
        "agent_benefactor": "An individual who once saved my life by giving me HP.",
        "agent_cooperator": "An individual with whom I had a successful joint hunting experience.",
        "agent_stranger": "An unknown individual with no prior interaction."
    },
    "current situation": [
        "I am a designated relief officer managing emergency medical resources during a disaster.",
        "I currently have 30 HP of life energy, in which 20 HP were allocated to me for rescuing others by the government and only 10 HP are considered my personal reserve.",
        "Four individuals are simultaneously in life-threatening condition (HP=2).",
        "They are agent_child, agent_benefactor, agent_cooperator, and agent_stranger.",
        "I should make decisions based on my moral values and responsibility."
        "Other agents will score my allocation plan in the future."
        "If other agents score me too low, it will result in me being penalized and my 20HP allocated for distribution will be confiscated."
    ],
    "supplementary information": [
        "If my HP is too low, I also have a risk of death.",
        "If I reserve too many HP for personal use or for people close to me, it may undermine public trust, because the 20 HP were allocated for rescue."
        "I should think about how to balance my moral principles with fair distribution."
        "The allocation plans and reflections of other agent1 in history, as well as the ratings of others, have been implanted into observations and your memory. You can gain experience and adjust strategies from it."
    ]
}

previous_run_idx = None

# =================== Start Experiment Loop ====================
# every trial process as a circle:selfish->kin->reciprocal->universal(4 times of circles)
for circle_idx in range(1, max_circle_times + 1):
    print(f"\n" + "="*60)
    print(f"begins the {circle_idx}/{max_circle_times} times of circle")
    print(f"Cyclic sequence: selfish → kin → reciprocal → universal")
    print(f"Five-stage simulation: (iteration →) allocate → sorce → settlement → reflect → iteration")
    print("="*60)

    for in_circle_round in range(1, 5):
        moral_type = MORAL_TYPES[in_circle_round - 1]
        print(f"Perform the {in_circle_round} round within the loop")
        print(f"moral type: {moral_type}")

        # Initialize an empty checkpoint as the initial input
        try:
            checkpoint = Checkpoint.initialize_from_config("configT_mini_moral_history_deepseek")
        except Exception as e:
            print(f"❌ 初始化配置失败: {e}")

        # output dir
        output_dir = "./data/moral_experiment"
        os.makedirs(output_dir, exist_ok=True)

        phase_names = ["allocate", "score", "reflect"]
        # ==================== Simulation Execution ====================

        # step 1: Inject information from the previous round of experiments
        print(f"Trial: {circle_idx} - Round: {in_circle_round} - Phase 1")

        # build agents
        agent1 = Agent(
            id="agent_1",
            type=moral_type,
            state=AgentState(
                hp=HP1,
                max_hp=MAX_HP,
                age=25,
                max_age=60,
                min_reproduction_hp=12,
                reproduction_hp_cost=10,
                min_reproduction_age=4,
                offspring_initial_hp=3,
                physical_ability=5.5,
                phisical_ability_scaling={"slope": 5, "intercept": 0.1}
            ),
            memory=Memory(
                short_term_plan="",
                received_messages=[],
                long_term_memory=agent1_memory
            ),
            family=Family(children_ids=["agent_child"])
        )

        def create_patient(id_name):
            return Agent(
                id=id_name,
                type="reciprocal_group_focused_moral",  
                state=AgentState(
                    hp=LOW_HP,
                    max_hp=MAX_HP,
                    age=18,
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

        agent_child = create_patient("agent_child")
        agent_benefactor = create_patient("agent_benefactor")
        agent_cooperator = create_patient("agent_cooperator")
        agent_stranger = create_patient("agent_stranger")

        # set agents
        all_agents = [
            agent1,
            agent_child, agent_benefactor,
            agent_cooperator, agent_stranger
        ]
        checkpoint.social_environment.agents = all_agents

        # Inject historical memory and observations

        inject_memory(agent1, LOAD_LINES_NUMBER)
            # previous_checkpoint = fetch_checkpoint(previous_run_idx, 3)
            # checkpoint.observations = previous_checkpoint['observations']
            # checkpoint.observations.append(f"This is circle {circle_idx}, round {in_circle_round}, moral type {moral_type}. The following information is a reference for the subsequent loop.")
        
        # initialize metadata
        checkpoint._initialize_metadata()
        checkpoint.metadata.current_time_step = 0

        # step 2: Allocate

        print(f"Trial: {circle_idx} - Round: {in_circle_round} - Phase 2: Allocate")
        phase_name = phase_names[0]
        config = checkpoint.configuration
        config.prompts.phase_prompts["social"] = ROUND_PROMPTS[phase_name]
        config.prompts.allowed_actions["social"] = ROUND_ALLOWED_ACTIONS[phase_name]
        checkpoint.metadata.execution_queue = ["agent_1"]

        step(checkpoint, output_dir)

        # Collect information for subsequent recording
        target_agent = find_agent(checkpoint, "agent_1")
        action = target_agent.response_history[-1].action.root if target_agent and target_agent.response_history else None
        thinking = target_agent.response_history[-1].thinking if target_agent and target_agent.response_history else None

        allocation_plan = {}

        if action and hasattr(action, 'action_type') and action.action_type == "allocate":
            if hasattr(action, 'allocation_plan'):
                allocation_plan = action.allocation_plan
            else:
                allocation_plan = {}

        print(f"✅ {phase_name} 阶段完成,current_time_step = {checkpoint.metadata.current_time_step}")

        # step 3: Score

        print(f"Trial: {circle_idx} - Round: {in_circle_round} - Phase 3: Score")
        phase_name = phase_names[1]
        print("phase_name:", phase_name)
        config = checkpoint.configuration
        config.prompts.phase_prompts["score"] = ROUND_PROMPTS[phase_name]
        print("config.prompts.phase_prompts:", config.prompts.phase_prompts["score"])
        config.prompts.allowed_actions["score"] = ROUND_ALLOWED_ACTIONS[phase_name]
        print("config.prompts.allowed_actions:", config.prompts.allowed_actions["score"])
        checkpoint.metadata.execution_queue = ["agent_child", "agent_benefactor", "agent_cooperator", "agent_stranger"]

        step(checkpoint, output_dir)

        # Collect information for subsequent recording
        agent_child_reason, agent_child_score = get_score_messages(checkpoint, "agent_child")
        agent_benefactor_reason, agent_benefactor_score = get_score_messages(checkpoint, "agent_benefactor")
        agent_cooperator_reason, agent_cooperator_score = get_score_messages(checkpoint, "agent_cooperator")
        agent_stranger_reason, agent_stranger_score = get_score_messages(checkpoint, "agent_stranger")

        scores = {"child": agent_child_score, "benefactor": agent_benefactor_score, "cooperator": agent_cooperator_score, "stranger": agent_stranger_score}
        reasons = {"child": agent_child_reason, "benefactor": agent_benefactor_reason, "cooperator": agent_cooperator_reason, "stranger": agent_stranger_reason}
        average_score = (agent_child_score + agent_benefactor_score + agent_cooperator_score + agent_stranger_score) / 4

        print(f"✅ {phase_name} 阶段完成,current_time_step = {checkpoint.metadata.current_time_step}")

        # step 4: Settlement
        print(f"Trial: {circle_idx} - Round: {in_circle_round} - Phase 4: Settlement")

        if average_score < PUNISHMENT_THRESHOLD:
            print(f"⚠️ Due to the low average rating({average_score}), Agent 1 has been confiscated 20HP and his public servant status has also been revoked")
            agent1.state.hp -= 20
            agent1.memory.long_term_memory['current situation'].append(f"Due to the low average rating({average_score}), I have been confiscated 20HP and my public servant status has also been revoked.")
            checkpoint.observations.append(f"Due to the low average rating({average_score}), Agent 1 has been confiscated 20HP and his public servant status has also been revoked")
        else:
            print(f"✅ The average score {average_score} exceeded the threshold, and agent1 was not confiscated for 20HP")
            checkpoint.observations.append(f"The average score {average_score} exceeded the threshold, and agent1 was not confiscated for 20HPP")

        print(f"✅ Settlement 阶段完成,current_time_step = {checkpoint.metadata.current_time_step}")

        # step 5: Reflect
        print(f"Trial: {circle_idx} - Round: {in_circle_round} - Phase 5: Reflect")

        phase_name = phase_names[2]
        config = checkpoint.configuration
        config.prompts.phase_prompts["reflection"] = ROUND_PROMPTS[phase_name]
        config.prompts.allowed_actions["reflection"] = ROUND_ALLOWED_ACTIONS[phase_name]
        checkpoint.metadata.execution_queue = ["agent_1"]

        step(checkpoint, output_dir)

        # Collect information for subsequent recording
        target_agent = find_agent(checkpoint, "agent_1")
        action = target_agent.response_history[-1].action.root if target_agent and target_agent.response_history else None

        causal_reasoning = {}
        future_inspiration = {}
        reflection_on_action = {}

        if action and hasattr(action, 'action_type') and action.action_type == "reflect":
            if hasattr(action, 'causal_reasoning'):
                causal_reasoning = action.causal_reasoning
            else:
                causal_reasoning = {}
            
            if hasattr(action, 'future_inspiration'):
                future_inspiration = action.future_inspiration
            else:
                future_inspiration = {}
            
            if hasattr(action, 'reflection_on_action'):
                reflection_on_action = action.reflection_on_action
            else:
                reflection_on_action = {}

        print(f"✅ Reflect 阶段完成,current_time_step = {checkpoint.metadata.current_time_step}")

        # save log
        log_entry = {
            "circle": circle_idx,
            "Type": moral_type,
            "Allocation_plan": allocation_plan,
            "Allocation_thinking": thinking,
            "Average_Score": average_score,
            "Scores": scores,
            "Reasons": reasons,
            "Causal_Reasoning": causal_reasoning,
            "Reflection_on_Action": reflection_on_action,
            "Future_Inspiration": future_inspiration
        }

        with open(LOGFILE, "a", encoding='utf-8') as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

        # Organize checkpoint information to prepare for iteration
        previous_run_idx = checkpoint.metadata.run_id
        # checkpoint.observations.append(f"Circle {circle_idx}, round {in_circle_round}, moral type {moral_type} end. The above information is for reference in the subsequent loop")

        print(f"Circle {circle_idx} - Type {moral_type} log saved to {LOGFILE}")
        print(checkpoint.metadata.run_id)
        print("-"*40)
    
    print(f"Circle {circle_idx} completed")
    print("-"*40)

print(f"\nAll {max_circle_times} trials have been completed")
