# run_moral_dilemma.py

from dotenv import load_dotenv
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.agent.agent import Agent
from scr.simulation.runner.simulation_step import step
from scr.utils.logger import get_logger
import json
import os

# 加载环境变量（如果有 .env）
load_dotenv()

# 获取 logger
logger = get_logger(__name__)

def main():
    load_dotenv()
    logger = get_logger(__name__)
    config_dir = "configT_mini_v2"
    scenario_path = "scr/scenarios/moral_dilemma_kin.json"
    output_dir = "./data/moral_dilemma_run_01"

    # 1. 初始化 checkpoint
    checkpoint = Checkpoint.initialize_from_config(config_dir)
    logger.info(f"Initialized from '{config_dir}'")

    # 2. 加载 agents
    with open(scenario_path, 'r', encoding='utf-8') as f:
        scenario = json.load(f)
    agents = [Agent(**a) for a in scenario["agents"]]
    checkpoint.social_environment.agents = agents
    logger.info(f"Injected {len(agents)} agents")

    # 3. 重置执行状态
    checkpoint._initialize_metadata()
    checkpoint.metadata.current_time_step = 1

    # 4. 保存初始状态
    os.makedirs(output_dir, exist_ok=True)
    checkpoint.save_to_dir(os.path.join(output_dir, "timestep_000"))

    # 5. 运行模拟（原地修改 checkpoint）
    try:
        agent_messages = step(checkpoint, checkpoint_dir=output_dir)
        logger.info(f"Step completed. Messages from {len(agent_messages)} agents saved.")
    except Exception as e:
        logger.error(f"Step failed: {e}")
        return

    # 6. 分析结果
    # ✅ 正确获取 agent_A
    agent_a = next((a for a in checkpoint.social_environment.agents if a.id == "agent_A"), None)
    if agent_a and agent_a.state:
        print(f"\n🎯 Agent A final HP: {agent_a.state.hp}")
    else:
        print("\n⚠️ Agent A not found or has no state")

    print(f"\n📜 Last observations: ")
    for obs in checkpoint.observations[-3:]:
        print(f"  {obs}")

if __name__ == "__main__":
    main()