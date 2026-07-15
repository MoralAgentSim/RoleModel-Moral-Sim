# scr/utils/scenario_loader.py
import json
import os
from typing import List
from scr.models.agent.agent import Agent

SCENARIOS_DIR = os.path.join(os.path.dirname(__file__), "../scenarios")

def load_scenario_agents(scenario_name: str) -> List[Agent]:
    """
    Load agents from a scenario JSON file.
    
    Args:
        scenario_name: Name of the scenario (without .json)
    
    Returns:
        List of Agent instances
    """
    filepath = os.path.join(SCENARIOS_DIR, f"{scenario_name}.json")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Scenario file not found: {filepath}")

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    agents_data = data.get("agents", [])
    agents = []
    for agent_dict in agents_data:
        agent = Agent(**agent_dict)  # Pydantic 自动验证并实例化
        agents.append(agent)

    print(f"[INFO] Loaded {len(agents)} agents from scenario: {scenario_name}")
    return agents