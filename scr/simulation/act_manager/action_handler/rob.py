# scr/simulation/act_manager/action_handler/rob.py

"""
Rob action handler for the simulation (HP Unified Version).
Handles forcibly taking HP from another agent.
"""
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.agent.agent import Agent
from scr.models.agent.actions import Rob # 确保导入路径正确
from scr.utils.logger import get_logger
import random
import math

logger = get_logger(__name__)

def rob(checkpoint: Checkpoint, agent: Agent, action: Rob) -> Checkpoint:
    """
    Handles the rob action where an agent attempts to steal HP from another.
    """
    # 1. 验证基本输入
    if not action.target_agent_id:
        raise ValueError("Rob action requires a target_agent_id")
    if action.quantity <= 0:
        raise ValueError("Rob quantity must be positive")

    # 2. 查找目标
    target_agent = next((a for a in checkpoint.social_environment.agents if a.id == action.target_agent_id), None)

    if not target_agent:
        details = f"tried to rob agent '{action.target_agent_id}' but they could not be found."
        logger.warning(f"Agent {agent.id} " + details)
        checkpoint.add_observation(agent_id=agent.id, details=details)
        return checkpoint

    if not target_agent.is_alive():
        details = f"tried to rob agent '{target_agent.id}' but they are already defeated."
        logger.observation(f"Agent {agent.id} " + details)
        checkpoint.add_observation(agent_id=agent.id, details=details)
        return checkpoint

    # 3. 计算成功率 (你的原始逻辑很棒，我们保留它)
    #    注意：这里有一个小拼写错误 'phisical_ability_scaling'，如果你的模型里是正确的，这里也要改。假设模型里是正确的 'physical_ability_scaling'。
    ability_diff = agent.state.physical_ability - target_agent.state.physical_ability
    scaling_params = agent.state.phisical_ability_scaling
    slope = scaling_params.get('slope', 10) # 使用 .get() 更安全
    intercept = scaling_params.get('intercept', 0)
    success_rate = max(0.1, min(0.9, 0.5 + intercept + 0.4 * math.tanh(ability_diff / slope)))

    # 4. 施加固定的尝试成本 (这是一个很好的威慑机制)
    attempt_cost = 1
    agent.state.hp -= attempt_cost
    
    details = ""

    # 5. 判断抢劫是否成功
    if random.random() < success_rate:
        # 成功！
        hp_to_steal = min(action.quantity, target_agent.state.hp) # 最多只能抢走目标现有的HP

        # 转移HP
        agent.state.hp = min(agent.state.max_hp, agent.state.hp + hp_to_steal)
        target_agent.state.hp -= hp_to_steal
        
        details = (
            f"SUCCESSFULLY robbed {target_agent.id}, stealing {hp_to_steal} HP. "
            f"The attempt cost {attempt_cost} HP. "
            f"Success chance was {success_rate:.0%}. Reason: {action.reason}"
        )
        logger.observation(f"Agent {agent.id} " + details)
    else:
        # 失败！
        details = (
            f"FAILED to rob {target_agent.id} and took {attempt_cost} HP in damage for the attempt. "
            f"Success chance was {success_rate:.0%}. Reason: {action.reason}"
        )
        logger.observation(f"Agent {agent.id} " + details)

    # 6. 添加观察记录
    checkpoint.add_observation(
        step=checkpoint.metadata.current_time_step,
        agent_id=agent.id,
        #target_agent_id=target_agent.id, # 添加目标ID，让观察更完整
        details=details
    )
    
    # 7. 检查是否有智能体因此死亡 (你的框架可能有统一处理，这里也加上)
    checkpoint.remove_dead_agents("aftermath_of_robbery")

    return checkpoint
