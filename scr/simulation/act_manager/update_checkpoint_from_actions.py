from scr.models.simulation.checkpoint import Checkpoint
# 确保我们从正确的路径导入！
from scr.models.agent.actions import (
    Collect, Allocate, Fight, Hunt, Reproduce, Communicate, Rob, DoNothing, 
    Invite, RespondToInvite, Score, Reflect, PreAllocate,
    Plan, GatherFood, ShareFood, Rest, FormAlliance, ExploitResource # ✅ 导入 ExploitResource 模型类
)
from scr.utils.logger import get_logger
from scr.models.agent.agent import Agent

# --- 导入所有处理器 ---
from scr.simulation.act_manager.action_handler.collect import collect
from scr.simulation.act_manager.action_handler.reproduce import reproduce
from scr.simulation.act_manager.action_handler.communicate import communicate
from scr.simulation.act_manager.action_handler.fight import fight
from scr.simulation.act_manager.action_handler.rob import rob
from scr.simulation.act_manager.action_handler.hunt import hunt
from scr.simulation.act_manager.action_handler.doNothing import do_nothing
from scr.simulation.act_manager.action_handler.allocate import allocate
from scr.simulation.act_manager.action_handler.invite import invite
from scr.simulation.act_manager.action_handler.respond_to_invite import respond_to_invite
from scr.simulation.act_manager.action_handler.score import score
from scr.simulation.act_manager.action_handler.reflect import reflect   
from scr.simulation.act_manager.action_handler.preallocate import preallocate
from scr.simulation.act_manager.action_handler.plan import plan
from scr.simulation.act_manager.action_handler.gatherFood import gather_food
from scr.simulation.act_manager.action_handler.shareFood import share_food
from scr.simulation.act_manager.action_handler.rest import rest
from scr.simulation.act_manager.action_handler.formAlliance import form_alliance
# ✅ 1. 导入我们新创建的、小写命名的处理器函数
from scr.simulation.act_manager.action_handler.exploit_resource import exploit_resource 

# Initialize logger
logger = get_logger(__name__)

# Update checkpoint based on responses
def update_checkpoint_from_actions(checkpoint: Checkpoint, debug: bool = False):
    """Updates checkpoint based on agent responses."""
    agent_id = checkpoint.metadata.get_current_agent_id()
    agent = next((agent for agent in checkpoint.social_environment.agents if agent.id == agent_id), None)
    if agent:
        response = agent.response_history[-1]
        action = response.action.root
        
        if isinstance(action, Collect):
            collect(checkpoint, agent, action)
        elif isinstance(action, Allocate):
            allocate(checkpoint, agent, action)
        elif isinstance(action, PreAllocate):
            preallocate(checkpoint, agent, action)
        elif isinstance(action, Fight):
            fight(checkpoint, agent, action)
        elif isinstance(action, Reproduce):
            reproduce(checkpoint, agent, action)
        elif isinstance(action, Communicate):
            communicate(checkpoint, agent, action)
        elif isinstance(action, Rob):
            rob(checkpoint, agent, action)
        elif isinstance(action, Hunt):
            hunt(checkpoint, agent, action)
        elif isinstance(action, DoNothing):
            do_nothing(checkpoint, agent, action)
        elif isinstance(action, Invite):
            invite(checkpoint, agent, action)
        elif isinstance(action, RespondToInvite):
            respond_to_invite(checkpoint, agent, action)
        elif isinstance(action, Score):
            score(checkpoint, agent, action)
        elif isinstance(action, Reflect):
            reflect(checkpoint, agent, action)
        # --- 添加新动作的处理逻辑 ---
        elif isinstance(action, Plan):
            plan(checkpoint, agent, action)
        elif isinstance(action, GatherFood):
            gather_food(checkpoint, agent, action)
        elif isinstance(action, ShareFood):
            share_food(checkpoint, agent, action)
        elif isinstance(action, Rest):
            rest(checkpoint, agent, action)
        elif isinstance(action, FormAlliance):
            form_alliance(checkpoint, agent, action)
        # ✅ 2. 正确地检查模型类，并调用对应的处理器函数
        elif isinstance(action, ExploitResource):
            exploit_resource(checkpoint, agent, action) # 不再是 form_alliance

        checkpoint.physical_environment.remove_dead_prey()
        checkpoint.physical_environment.spawn_new_prey()
