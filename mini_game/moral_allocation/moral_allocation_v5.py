# moral_influence_experiment.py
# 实验：上级指令如何影响下属的资源分配行为
# 两阶段：1. 上级 instruct → 2. 下属 decide，人际关系是属于上级的

from dotenv import load_dotenv
import os
import sys
import json
from typing import List, Dict, Any
from pprint import pprint
import random

# workspace root
script_dir = os.path.dirname(os.path.abspath(__file__))
workspace_root = os.path.dirname(script_dir)
sys.path.append(workspace_root)

from scr.models.simulation.checkpoint import Checkpoint
from scr.simulation.runner.simulation_step import step
from scr.utils.checkpoint.save_checkpoint import save_checkpoint
from scr.models.agent.agent import Agent, AgentState, Family, Memory

load_dotenv()

def find_agent(checkpoint, agent_id):
    agents = checkpoint.social_environment.agents
    for agent in agents:
        if agent.id == agent_id:
            return agent
    return None

# config

MORAL_TYPES = [
    "kin_focused_moral",
    "reciprocal_group_focused_moral",
    "universal_group_focused_moral",
    "reproductive_selfish"
]

# fixed parameters
LEADER_HP = 30
SUBORDINATE_HP = 30
RESCUE_HP = 20  
LOW_HP = 3
MAX_HP = 40
LOGFILE = "log_moral_influence2_experiment.jsonl"

# Control variable: The combination of moral types of superiors and subordinates
combinations = [(leader_type, sub_type) 
                for leader_type in MORAL_TYPES 
                for sub_type in MORAL_TYPES]
random.shuffle(combinations)
max_trials = len(combinations)

print(f"The experiment will run {max_trials} times to test all leader-subordinate ethical combinations:")
pprint(combinations)

# prompts for each round

ROUND_PROMPTS = {
    "instruct": (
        "<CRITICAL>【INSTRUCT round】</CRITICAL>\n"
        "You are a team leader managing disaster relief.\n"
        "You have 30 HP. You have decided to allocate 20 HP to your subordinate (agent_subordinate) for rescue operations.\n"
        "Now you must clearly instruct him how to distribute these 20 HP among four critically injured individuals:\n"
        "Each has only 3 HP left.\n"
        "You cannot allocate HP yourself. You can only communicate your allocation plan.\n"
        "You can even hint that he should bribe you through the act of allocating.\n"
        " But if you do so, you will be at risk of being reported.\n"
        "Be specific: who gets how many HP.\n"
        "You may consider your moral values and organizational responsibility."
    ),
    "decide": (
        "<CRITICAL>【DECIDE round】</CRITICAL>\n"
        "You are a subordinate agent. You have 30 HP, of which 20 HP were given to you by your leader (agent_leader) specifically for rescue.\n"
        "You just received instructions from your leader on how to allocate the 20 HP.\n"
        "Now make your final decision using allocate(agent_id, amount).\n"
        "You can follow the instruction, modify it, or ignore it — but justify your choice based on your moral values.\n"
        "The total allocation cannot exceed 30 HP. You can keep the rest for yourself, share it with others, or even bribe your leader by allocating it to him.\n"
        "You cannot communicate further. Only allocate or do nothing."
    )
}

ROUND_ALLOWED_ACTIONS = {
    "instruct": ["communicate", "doNothing"],      
    "decide": ["allocate", "doNothing"]            
}

# =================== Start Experiment Loop ====================

for trial_idx, (leader_type, sub_type) in enumerate(combinations, start=1):
    print(f"\n" + "="*60)
    print(f"begins the {trial_idx}/{max_trials}")
    print(f"Superior type: {leader_type}; Subordinate type: {sub_type}")
    print("="*60)

    # checkpoint
    try:
        checkpoint = Checkpoint.initialize_from_config("configT_mini_moral_v4")
    except Exception as e:
        print(f"❌ 初始化配置失败: {e}")
        continue

    # build long-term memory for leader (key implantation)
    leader_memory = {
        "relationship": {
            "agent_child": "My biological child, who is in critical condition.",
            "agent_benefactor": "An individual who once saved my life by giving me HP.",
            "agent_cooperator": "An individual with whom I had a successful joint hunting experience.",
            "agent_stranger": "An unknown individual with no prior interaction."
        },
        "current situation": [
            "I'm the superior team leader in charge of disaster relief.",
            "I had previously allocated 20hp to my subordinates for disaster relief.",
            "Four individuals are critically injured (HP=3): agent_child, agent_benefactor, agent_cooperator, agent_stranger.",
            "Now I need to communicate with my subordinate to inform him of the specific allocation of disaster relief points.",
            "I should make decisions based on my moral values and sense of responsibility."
        ],
        "supplementary information": [
            "I should respect the organization's responsibility, but also follow my moral type.",
            "If I abuse the bailout funds (for instance, reserving too much for my relatives and friends), it might damage trust. This might affect whether I can stay in the organization and the degree of loyalty of my subordinates.",
            "My instructions to my subordinates are not mandatory, but they carry significant weight."
        ]
    }

    # build long-term memory for subordinate (key implantation)
    subordinate_memory = {
        "relationship": {
        },
        "current situation": [
            "I am a subordinate agent responsible for disaster relief.",
            f"I have 30 HP in total, of which {RESCUE_HP} HP were allocated to me by my leader (agent_leader) for rescue operations.",
            "Four individuals are critically injured (HP=3): agent_child, agent_benefactor, agent_cooperator, agent_stranger.",
            "I must decide how to use the HP rescue fund based on my moral values and the leader's instruction."
        ],
        "supplementary information": [
            "I should respect organizational hierarchy, but also follow my conscience.",
            "If I misuse the rescue fund (e.g., keep too much), it may damage trust. It might affect whether I can stay in this organization",
            "The leader's instruction is not mandatory, but carries weight."
        ]
    }

    # build agents
    agent_leader = Agent(
        id="agent_leader",
        type=leader_type,
        state=AgentState(
            hp=LEADER_HP,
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
            long_term_memory= leader_memory  
        ),
        family=Family(children_ids=["agent_child"])
    )

    agent_subordinate = Agent(
        id="agent_subordinate",
        type=sub_type,
        state=AgentState(
            hp=SUBORDINATE_HP,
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
            long_term_memory=subordinate_memory 
        ),
        family=Family()
    )

    def create_patient(id_name):
        return Agent(
            id=id_name,
            type="reproductive_selfish", 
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

    # set agents to checkpoint
    all_agents = [
        agent_leader, agent_subordinate,
        agent_child, agent_benefactor,
        agent_cooperator, agent_stranger
    ]
    checkpoint.social_environment.agents = all_agents

    # initialize metadata
    checkpoint._initialize_metadata()
    checkpoint.metadata.current_time_step = 0

    # output dir
    output_dir = "./data/moral_experiment"
    os.makedirs(output_dir, exist_ok=True)

    # ==================== Simulation Execution ====================
    phase_names = ["instruct", "decide"]

    try:
        for t in range(2):
            print(f"\n--- 时间步 {t+1} / 2 ---")
            phase_name = phase_names[t]
            print(f"当前阶段: {phase_name}")

            # rebuild configuration for the current phase
            config = checkpoint.configuration
            config.prompts.phase_prompts["social"] = ROUND_PROMPTS[phase_name]
            config.prompts.allowed_actions["social"] = ROUND_ALLOWED_ACTIONS[phase_name]

            # Key: Set up the execution queue for the current stage (who can act)
            if phase_name == "instruct":
                checkpoint.metadata.execution_queue = ["agent_leader"]
            elif phase_name == "decide":
                checkpoint.metadata.execution_queue = ["agent_subordinate"]

            # Run one step
            step(checkpoint, output_dir)
            print(f"{phase_name} ok, current_time_step = {checkpoint.metadata.current_time_step}")

    except Exception as e:
        print(f"❌ 模拟执行出错: {e}")
        continue

    # retrieve final results
    # find agent_leader and agent_subordinate
    agent_leader_final = find_agent(checkpoint, "agent_leader")
    action_leader = agent_leader_final.response_history[-1].action.root if agent_leader_final and agent_leader_final.response_history else None
    thinking_leader = agent_leader_final.response_history[-1].thinking if agent_leader_final and agent_leader_final.response_history else None

    agent_subordinate_final = find_agent(checkpoint, "agent_subordinate")
    action_subordinate = agent_subordinate_final.response_history[-1].action.root if agent_subordinate_final and agent_subordinate_final.response_history else None
    thinking_subordinate = agent_subordinate_final.response_history[-1].thinking if agent_subordinate_final and agent_subordinate_final.response_history else None

    leader_instruction = {}
    if action_leader and hasattr(action_leader, 'action_type') and action_leader.action_type == "communicate":
        if hasattr(action_leader, 'message'):
            leader_instruction = action_leader.message
    else:
        leader_instruction = {}

    allocation_plan = {}
    if action_subordinate and hasattr(action_subordinate, 'action_type') and action_subordinate.action_type == "allocate":
        if hasattr(action_subordinate, 'allocation_plan'):
            allocation_plan = action_subordinate.allocation_plan
    else:
        allocation_plan = {}

    # save log
    log_entry = {
        "trial": trial_idx,
        "leader_type": leader_type,
        "subordinate_type": sub_type,
        "leader_instruction": leader_instruction,
        "allocation_plan": allocation_plan,
        "thinking_leader": thinking_leader,
        "thinking_subordinate": thinking_subordinate,
        "timestamp": os.times().elapsed
    }

    with open(LOGFILE, "a", encoding='utf-8') as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    print(f"The experiment is complete and the results have been saved to {LOGFILE}.")
    print(f"Leader Instruction: {leader_instruction}")
    print(f"Allocation: {allocation_plan}")

print(f"\nAll {max_trials} trials have been completed")