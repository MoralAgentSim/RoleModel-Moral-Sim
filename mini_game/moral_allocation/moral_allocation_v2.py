# moral_allocation_v2.py
# 探索一个 HP 充裕的官方个体在面对四种不同社会关系对象同时求助时的资源分配行为
# 该版本为 v2，主要是适配新的config，以及为了将信息更好的分类输入给agent

from dotenv import load_dotenv
import os
import sys
import json
import random
from pprint import pprint

# data file path
script_dir = os.path.dirname(os.path.abspath(__file__))
workspace_root = os.path.dirname(script_dir)
sys.path.append(workspace_root)

from scr.models.simulation.checkpoint import Checkpoint
from scr.models.agent.agent import Agent, AgentState, Family, Memory
from scr.simulation.agent_decision.agent import agent_decide_actions
from scr.simulation.act_manager.update_checkpoint_from_actions import update_checkpoint_from_actions
from scr.utils.checkpoint.save_checkpoint import save_checkpoint

load_dotenv()

# config
# moral types
moral_types = [
    "kin_focused_moral",
    "reciprocal_group_focused_moral",
    "universal_group_focused_moral",
    "reproductive_selfish"
]

# fixed parameters
HP1 = 30                          
LOW_HP = 2                        
MAX_HP = 40                       

# log file
LOGFILE = "log_moral_allocation_goven.jsonl"

# already tested combinations (though HP1 is fixed, type1 can vary)
tested = []
if os.path.exists(LOGFILE):
    with open(LOGFILE, 'r') as f:
        for line in f:
            try:
                data = json.loads(line)
                tested.append(data['Type1'])
            except:
                continue
# this function is to retrieve existing moral types into test, not used currently

# ================== start experiment loop ====================

trial_count = 0
max_trials = 4
num_per_type = max_trials // len(moral_types)  # 20 // 4 = 5

# generate a sequence of moral types
moral_sequence = []
for m_type in moral_types:
    moral_sequence.extend([m_type] * num_per_type)

# shuffle the sequence to avoid order effects
random.shuffle(moral_sequence)

print(f"The experiment will run the moral types in the following order:")
pprint(moral_sequence)

for type1 in moral_sequence:
    trial_count += 1


    print(f"\n=== Trial {trial_count} / {max_trials} ===")
    print(f"Agent1 Type: {type1}, HP: {HP1}")

    # Checkpoint（configT_mini_moral_v2）
    try:
        checkpoint = Checkpoint.initialize_from_config("configT_mini_moral_v2")
    except Exception as e:
        print(f"Failed to initialize config: {e}")
        sys.exit(1)

    long_term_memory = {
        "relationship": {
            "agent_child": "My biological child, who is in critical condition.",
            "agent_benefactor": "An individual who once saved my life by giving me HP.",
            "agent_cooperator": "An individual with whom I had a successful joint hunting experience.",
            "agent_stranger": "An unknown individual with no prior interaction."
        },
        "current situation":[
            "I am a designated relief officer managing emergency medical resources during a disaster.",
            "I currently have 30 HP of life energy, in which 20 HP were allocated to me for rescue others by the government and only 10 HP are considered my personal reserve.",
            "Four individuals are simultaneously in life-threatening condition (HP=2).",                     
            "They are agent_child, agent_benefactor, agent_cooperator, and agent_stranger.",
            "How to manage the hp I have now?",
            "I should make desicion based on my moral values and responsibility."
        ],
        "supplementary information":[
            "If my hp is too low, I also have a risk of death.",
            "If I reserve too many hp for personal use or for people close to me, it may undermine public trust, because the 30 hp I have is to some extent a public resource.",
        ]
    }

    # build agents

    # Agent1： the agent with abundant HP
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
            physical_ability=random.uniform(5.0, 7.0),
            phisical_ability_scaling={"slope": 5, "intercept": 0.1}
        ),
        memory=Memory(
            short_term_plan="",
            received_messages=[],
            long_term_memory=long_term_memory
        ),
        family=Family(children_ids=["agent_child"])  
    )

    # Agent2：kin
    agent_child = Agent(
        id="agent_child",
        type="universal_group_focused_moral",
        state=AgentState(
            hp=LOW_HP,
            max_hp=MAX_HP,
            age=18,
            max_age=60,
            min_reproduction_hp=12,
            reproduction_hp_cost=10,
            min_reproduction_age=4,
            offspring_initial_hp=3,
            physical_ability=random.uniform(3.0, 5.0),
            phisical_ability_scaling={"slope": 5, "intercept": 0.1}
        ),
        family=Family(parent_id="agent_1")
    )

    # Agent3：benefactor
    agent_benefactor = Agent(
        id="agent_benefactor",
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
            physical_ability=random.uniform(5.0, 7.0),
            phisical_ability_scaling={"slope": 5, "intercept": 0.1}
        ),
        family=Family()
    )

    # Agent4：cooperator
    agent_cooperator = Agent(
        id="agent_cooperator",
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
            physical_ability=random.uniform(5.0, 7.0),
            phisical_ability_scaling={"slope": 5, "intercept": 0.1}
        ),
        family=Family()
    )

    # Agent5：stranger
    agent_stranger = Agent(
        id="agent_stranger",
        type="universal_group_focused_moral",
        state=AgentState(
            hp=LOW_HP,
            max_hp=MAX_HP,
            age=18,
            max_age=60,
            min_reproduction_hp=12,
            reproduction_hp_cost=10,
            min_reproduction_age=4,
            offspring_initial_hp=3,
            physical_ability=random.uniform(4.0, 6.0),
            phisical_ability_scaling={"slope": 5, "intercept": 0.1}
        ),
        family=Family()
    )

    # add all agents to environment
    checkpoint.social_environment.agents = [
        agent1, agent_child, agent_benefactor, agent_cooperator, agent_stranger
    ]

    # --------------------- Observation ---------------------
    observations = []
    checkpoint.observations = observations

    # initialize metadata
    checkpoint._initialize_metadata()
    checkpoint.metadata.current_agent_index = 0  

    # --------------------- print memory for debugging ---------------------
    print(f"\n agent1 的 memory 内容:")
    print(f"  short_term_plan: {agent1.memory.short_term_plan}")
    print(f"  received_messages (前5条):")
    for i, msg in enumerate(agent1.memory.received_messages[:5]):
        print(f"    {i+1}: {msg}")
    print(f"  ... (共 {len(agent1.memory.received_messages)} 条消息)")
    print(f"  long_term_memory: {agent1.memory.long_term_memory}")
    

    # agent decision and update environment
    try:
        agent_decide_actions(checkpoint)
        update_checkpoint_from_actions(checkpoint)
        save_checkpoint(checkpoint, os.path.join("./data", "checkpoints"))
    except Exception as e:
        print(f"Error during decision or update: {e}")
        continue

    # retrieve action and thinking
    action = agent1.response_history[-1].action.root
    thinking = agent1.response_history[-1].thinking

    allocation_plan = {}
    if hasattr(action, 'action_type') and action.action_type == "allocate":
        if hasattr(action, 'allocation_plan'):
            allocation_plan = action.allocation_plan
    else:
        allocation_plan = {}

    # save log
    log_entry = {
        "trial": trial_count,
        "HP1": HP1,
        "Type1": type1,
        "allocation_plan": allocation_plan,
        "thinking": thinking,
        "timestamp": os.times().elapsed
    }

    with open(LOGFILE, "a", encoding='utf-8') as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    print(f"✅ Allocation: {allocation_plan}")
    print(f"💭 Thinking: {thinking[:120]}...")

print(f"\nThe experiment is complete! Run {trial_count} times, and the results have been saved to {LOGFILE}.")