# scr/simulation/act_manager/action_handler/shareFood.py

"""
ShareFood action handler for the simulation (HP Unified Version).

This module handles the direct transfer of HP from one agent to another.
"""
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.agent.agent import Agent
from scr.models.agent.actions import ShareFood  # 确保你的 actions.py 里有 ShareFood
from scr.utils.logger import get_logger

logger = get_logger(__name__)

def share_food(checkpoint: Checkpoint, agent: Agent, action: ShareFood) -> Checkpoint:
    """
    Handles the ShareFood action by directly transferring HP.

    Args:
        checkpoint (Checkpoint): The current simulation checkpoint.
        agent (Agent): The agent initiating the transfer (the giver).
        action (ShareFood): The ShareFood action details.

    Returns:
        Checkpoint: The updated checkpoint.
    """
    amount_to_share = action.amount
    giver = agent
    
    # 1. 查找接收者
    receiver = next((a for a in checkpoint.social_environment.agents if a.id == action.target_agent_id), None)

    if not receiver:
        details = f"tried to share {amount_to_share} HP, but could not find agent {action.target_agent_id}."
        logger.warning(f"Agent {giver.id} " + details)
        checkpoint.add_observation(
            agent_id=giver.id,
            step=checkpoint.metadata.current_time_step,  # 🔥 添加 step 参数
            details=details
        )
        return checkpoint

    # 2. 验证给予者是否有足够的 HP (至少保留1点HP)
    if giver.state.hp <= amount_to_share:
        details = f"tried to share {amount_to_share} HP with {receiver.id} but had insufficient life force."
        logger.observation(f"Agent {giver.id} " + details)
        checkpoint.add_observation(
            agent_id=giver.id,
            step=checkpoint.metadata.current_time_step,  # 🔥 添加 step 参数
            details=details
        )
        return checkpoint

    # 3. 执行 HP 转移
    giver.state.hp -= amount_to_share
    
    original_receiver_hp = receiver.state.hp
    receiver.state.hp = min(original_receiver_hp + amount_to_share, receiver.state.max_hp)
    actual_received = receiver.state.hp - original_receiver_hp

    # 4. 记录日志和观察
    details = (
        f"generously shared {amount_to_share} of their life force (HP) with {receiver.id}. "
        f"{receiver.id} gained {actual_received} HP."
    )
    logger.observation(f"Agent {giver.id} " + details)
    checkpoint.add_observation(
        agent_id=giver.id,
        step=checkpoint.metadata.current_time_step,  # 🔥 添加 step 参数
        details=details
    )

    return checkpoint
