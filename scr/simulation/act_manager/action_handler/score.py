"""
Score action handler for the simulation.

This module handles the logic when one agent gives a score to another.
"""
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.agent.agent import Agent
from scr.models.agent.actions import Score as ScoreAction
from scr.utils.logger import get_logger

logger = get_logger(__name__)

def score(checkpoint: Checkpoint, agent: Agent, action: ScoreAction) -> Checkpoint:
    """
    Handles the Score action. An agent scores another agent based on their actions or reputation.

    This function:
    1. Finds the target agent.
    2. Logs the action as an observation for both the scorer and the target.
    3. (Optionally) Records the score in the agent's memory.

    Args:
        checkpoint (Checkpoint): The current simulation checkpoint.
        agent (Agent): The agent performing the score action.
        action (ScoreAction): The Score action details from the Pydantic model.

    Returns:
        Checkpoint: The updated checkpoint.
    """
    # 1. 查找目标智能体
    target_agent = next((a for a in checkpoint.social_environment.agents if a.id == action.target_agent_id), None)

    if not target_agent:
        logger.warning(f"Agent {agent.id} tried to score non-existent agent {action.target_agent_id}.")
        return checkpoint # 如果找不到目标，则直接返回，不执行任何操作

    # ✅ 核心修复：将所有 'action.score_reason' 替换为 'action.reason'
    # 2. 为打分者和被打分者创建并记录观察日志
    details_for_scorer = (
        f"gave a score of {action.score}/10 to agent {action.target_agent_id}. "
        f"Reason: {action.reason}"
    )

    logger.info(f"Agent {agent.id} " + details_for_scorer)
    checkpoint.add_observation(
        step=checkpoint.metadata.current_time_step,
        agent_id=agent.id,
        details=details_for_scorer
    )

    # 也为目标智能体添加一条观察记录，这样它就知道自己被评分了
    details_for_target = f"was given a score of {action.score}/10 by agent {agent.id}. Reason: {action.reason}"
    checkpoint.add_observation(
        step=checkpoint.metadata.current_time_step,
        agent_id=target_agent.id,
        details=details_for_target
    )
    
    # 3. (可选) 将评分记录存储在智能体的记忆中
    # 如果你的 Agent 模型有类似 'received_scores' 或 'social_memory' 的结构，可以在这里添加记录
    # 例如:
    # score_record = {
    #     "from_agent": agent.id,
    #     "score": action.score,
    #     "reason": action.reason,
    #     "timestamp": checkpoint.metadata.current_time_step
    # }
    # if hasattr(target_agent.memory, 'received_scores'):
    #     target_agent.memory.received_scores.append(score_record)

    return checkpoint
