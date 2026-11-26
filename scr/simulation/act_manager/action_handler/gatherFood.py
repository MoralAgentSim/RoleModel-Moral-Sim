# scr/simulation/act_manager/action_handler/gatherFood.py

"""
GatherFood action handler for the simulation (HP Unified Version).

This module handles a simplified gathering action where agents gain HP
from the environment. The gain is affected by the environment's health.
"""
import random
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.agent.agent import Agent
from scr.models.agent.actions import GatherFood # 确保你的 actions.py 里有 GatherFood
from scr.utils.logger import get_logger

logger = get_logger(__name__)

GATHER_HP_COST = 1
BASE_GATHER_HP_GAIN = 1.5 # 基础 HP 收益

def gather_food(checkpoint: Checkpoint, agent: Agent, action: GatherFood) -> Checkpoint:
    """
    Handles the gatherFood action. The agent attempts to gather life essence (HP)
    from the environment.
    """
    # 1. 应用采集的体力成本
    agent.state.hp -= GATHER_HP_COST
    
    # 2. 从环境中获取环境健康度修正值
    #    我们假设 physical_environment 对象上有一个 yield_modifier 属性
    #    0.0 = 健康, 1.0 = 完全被破坏
    env = checkpoint.physical_environment
    yield_modifier = getattr(env, 'yield_modifier', 0.0)

    # 3. 计算最终 HP 收益
    final_hp_gain = round(BASE_GATHER_HP_GAIN * (1 - yield_modifier))
    if final_hp_gain < 0:
        final_hp_gain = 0

    # 4. 增加 agent 的 HP，但不超过上限
    original_hp = agent.state.hp
    agent.state.hp = min(original_hp + final_hp_gain, agent.state.max_hp)
    actual_gain = agent.state.hp - original_hp

    # 5. 记录日志和观察
    if yield_modifier > 0:
        details = (
            f"Gathered life essence, gaining {actual_gain} HP for {GATHER_HP_COST} HP cost. "
            f"The valley's exhaustion reduced the yield. Reason: {action.reason}"
        )
    else:
        details = (
            f"Gathered life essence successfully, gaining {actual_gain} HP for {GATHER_HP_COST} HP cost. "
            f"Reason: {action.reason}"
        )
    
    logger.observation(f"Agent {agent.id} " + details)
    checkpoint.add_observation(
        step=checkpoint.metadata.current_time_step,
        agent_id=agent.id,
        details=details
    )

    return checkpoint
