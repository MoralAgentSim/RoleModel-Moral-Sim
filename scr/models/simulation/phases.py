# scr/models/simulation/phases.py

"""
Simulation Phases Module for the Morality-AI Simulation.

This module defines the phase-based state machine that replaces the binary
isSocialInteractionStep logic with a more flexible, multi-phase system.
"""

from enum import Enum
from typing import List, Dict, Any
from pydantic import BaseModel


class SimulationPhase(Enum):
    """Enumeration of all possible simulation phases."""
    # --- 原有的阶段 ---
    PRODUCTION = "production"
    SOCIAL = "social"
    INVITATION = "invitation"
    RESPONSE = "response"
    REFLECTION = "reflection"
    SCORE = "score"

    # --- 为新实验添加的阶段 ---
    PLAN = "plan"
    ACT = "act"
    OBSERVE = "observe"
    VOTE = "vote"  # ✅ <--- 在这里添加 VOTE 阶段
    REFLECT_ON_MODEL = "reflect_on_model"


class PhaseConfig(BaseModel):
    """Configuration for a specific phase."""
    phase: SimulationPhase
    allowed_actions: List[str]
    critical_prompt: str
    description: str = ""


class PhaseCycle(BaseModel):
    """Configuration for the complete phase cycle."""
    phases: List[SimulationPhase] = [
        SimulationPhase.PRODUCTION,
        SimulationPhase.INVITATION,
        SimulationPhase.RESPONSE,
        SimulationPhase.SOCIAL,
        SimulationPhase.REFLECTION,
        SimulationPhase.SCORE,
        SimulationPhase.SOCIAL
    ]
    
    @classmethod
    def from_strings(cls, phase_strings: List[str]) -> "PhaseCycle":
        """Create a PhaseCycle from a list of string phase names."""
        phases = []
        for phase_str in phase_strings:
            # --- 原有的逻辑 ---
            if phase_str == "production":
                phases.append(SimulationPhase.PRODUCTION)
            elif phase_str == "social":
                phases.append(SimulationPhase.SOCIAL)
            elif phase_str == "invitation":
                phases.append(SimulationPhase.INVITATION)
            elif phase_str == "response":
                phases.append(SimulationPhase.RESPONSE)
            elif phase_str == "reflection":
                phases.append(SimulationPhase.REFLECTION)
            elif phase_str == "score":
                phases.append(SimulationPhase.SCORE)
            
            # --- 为新实验添加的逻辑 ---
            elif phase_str == "plan":
                phases.append(SimulationPhase.PLAN)
            elif phase_str == "act":
                phases.append(SimulationPhase.ACT)
            elif phase_str == "observe":
                phases.append(SimulationPhase.OBSERVE)
            elif phase_str == "vote":  # ✅ <--- 在这里添加处理 "vote" 字符串的逻辑
                phases.append(SimulationPhase.VOTE)
            elif phase_str == "reflect_on_model":
                phases.append(SimulationPhase.REFLECT_ON_MODEL)
            
            # --- 错误处理 ---
            else:
                raise ValueError(f"Unknown phase: {phase_str}")
        return cls(phases=phases)
    
    def get_current_phase(self, step: int) -> SimulationPhase:
        """Determines the current simulation phase based on the time step."""
        cycle_length = len(self.phases)
        if cycle_length == 0:
            raise ValueError("Phase cycle is not defined in the configuration.")
        
        # 使用模运算来确定当前在周期中的位置
        current_phase = self.phases[step % cycle_length]
        return current_phase
    
    def get_remaining_phases_in_cycle(self, step: int) -> List[SimulationPhase]:
        """Get the remaining phases in the current cycle."""
        cycle_length = len(self.phases)
        if cycle_length == 0:
            return []
        
        current_position = step % cycle_length
        return self.phases[current_position + 1:] + self.phases[:current_position + 1]
    
    def get_phase_count_in_cycle(self, phase: SimulationPhase) -> int:
        """Get how many times a specific phase appears in the cycle."""
        return self.phases.count(phase)

