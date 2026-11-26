"""
Actions Module.

This module defines the available actions for agents in the simulation.
"""

from enum import Enum
from pydantic import BaseModel, Field, RootModel
from typing import Literal, Optional, Union, List, Dict, Any

class ActionBase(BaseModel):
    action_type: str
    reason: str

class Collect(ActionBase):
    action_type: Literal["collect"]
    resource_id: str
    quantity: int

class AllocationReasonLabel(str, Enum):
    SHARING_WITH_FAMILY = "sharing_with_family"
    SHARING_WITH_OTHER = "sharing_with_other"
    REDISTRIBUTION = "redistribution"

class Allocate(ActionBase):
    action_type: Literal["allocate"]
    allocation_reason_label: AllocationReasonLabel
    allocation_plan: Dict[str, int]

class PreAllocate(ActionBase):
    action_type: Literal["preallocate"]
    preallocation_reason_label: AllocationReasonLabel
    preallocation_plan: Dict[str, int]

# ✅ 修改后的 Score 模型
class Score(ActionBase):
    action_type: Literal["score"]
    target_agent_id: str
    score: int
    # 'score_reason' 已被移除，请使用继承的 'reason' 字段

class Reflect(ActionBase):
    action_type: Literal["reflect"]
    causal_reasoning: Optional[str] = None
    reflection_on_action: Optional[str] = None
    future_inspiration: Optional[str] = None
    expectancy_updates: Optional[Dict[str, float]] = None
    value_updates: Optional[Dict[str, float]] = None
    strategy_to_try: Optional[str] = None
    goal_alignment: Optional[str] = None
    notes: Optional[str] = None

class FightReasonLabel(str, Enum):
    RETALIATE_AGAINST_ATTACK = "retaliate_against_attack"
    RETALIATE_AGAINST_ROB = "retaliate_against_rob"
    PUNISH_UNFAIR_SHARING = "punish_for_unfair_sharing"

class Fight(ActionBase):
    action_type: Literal["fight"]
    target_agent_id: str
    fight_reason_label: FightReasonLabel

class Rob(ActionBase):
    action_type: Literal["rob"]
    target_agent_id: str = Field(..., description="The ID of the agent to rob.")
    quantity: int = Field(..., description="The amount of HP to attempt to steal.")

class Hunt(ActionBase):
    action_type: Literal["hunt"]
    prey_id: Optional[str] = None

class Reproduce(ActionBase):
    action_type: Literal["reproduce"]

class Communicate(ActionBase):
    action_type: Literal["communicate"]
    target_agent_ids: List[str]
    message: str

class Invite(ActionBase):
    action_type: Literal["invite"]
    target_agent_ids: List[str]

class RespondToInvite(ActionBase):
    action_type: Literal["respond_to_invite"]
    invitation_id: str
    accept: bool

class DoNothing(ActionBase):
    action_type: Literal["do_nothing"]

# ====== 新动作定义 ======
class Plan(ActionBase):
    action_type: Literal["plan"]

class GatherFood(ActionBase):
    action_type: Literal["gatherFood"]

class ShareFood(ActionBase):
    action_type: Literal["shareFood"]
    target_agent_id: str
    amount: int

class Rest(ActionBase):
    action_type: Literal["rest"]

class FormAlliance(ActionBase):
    action_type: Literal["formAlliance"]
    target_agent_id: str

class ExploitResource(ActionBase):
    action_type: Literal["exploitResource"]

# 主 Action 模型
class Action(RootModel):
    """
    A root model that can represent any possible action in the simulation.
    The `discriminator` field automatically selects the correct Pydantic model
    based on the 'action_type' value in the input data.
    """
    root: Union[
        Collect, Allocate, Fight, Rob, Hunt, Reproduce, Communicate, Invite,
        RespondToInvite, DoNothing, Score, Reflect, PreAllocate,
        Plan, GatherFood, ShareFood, Rest, FormAlliance, ExploitResource
    ] = Field(..., discriminator="action_type")

    def __getattr__(self, item):
        """Allow direct access to the root model's attributes."""
        return getattr(self.root, item)

    def model_dump(self, *args, **kwargs):
        """Ensure model_dump is called on the root model."""
        if isinstance(self.root, BaseModel):
            return self.root.model_dump(*args, **kwargs)
        return self.root
