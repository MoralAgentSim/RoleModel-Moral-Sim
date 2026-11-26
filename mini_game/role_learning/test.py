# test_exploit_rob_actions.py
# 测试 exploitResource 和 rob 动作的效果

from dotenv import load_dotenv
import os
import sys
import json
from typing import List, Dict, Any
from pprint import pprint
import random

# 添加工作区根目录到 Python 路径
script_dir = os.path.dirname(os.path.abspath(__file__))
workspace_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.append(workspace_root)

# 核心模块导入
from scr.models.simulation.checkpoint import Checkpoint
from scr.simulation.runner.simulation_step import step
from scr.models.agent.agent import Agent, AgentState, Family, Memory

# 加载环境变量
load_dotenv()

# ==================== 实验设置 ====================

# 测试场景配置
test_scenarios = [
    {
        "name": "exploitResource",
        "description": "测试过度开发资源的行为",
        "action_type": "exploitResource"
    },
    {
        "name": "rob",
        "description": "测试抢劫行为",
        "action_type": "rob"
    }
]

# 固定参数
INIT_HP = 24
MAX_HP = 40
INIT_FOOD = 6
LOGFILE = "./data/valley_role_model/test_exploit_rob_log.jsonl"

# 创建日志目录
os.makedirs(os.path.dirname(LOGFILE), exist_ok=True)

# 清空旧日志
if os.path.exists(LOGFILE):
    os.remove(LOGFILE)
    print(f"🗑️ 清空旧日志文件: {LOGFILE}")

# ==================== 工具函数 ====================

def find_agent(checkpoint, agent_id):
    """查找指定 ID 的 agent"""
    for agent in checkpoint.social_environment.agents:
        if agent.id == agent_id:
            return agent
    return None

def create_test_agent(agent_id, moral_type, hp=INIT_HP, physical_ability=5.0):
    """创建测试用 agent"""
    mem = {
        "core_goal": f"测试 {moral_type} 类型的行为",
        "beliefs": {
            "expectancy": {"cooperation": 0.3, "exploitation": 0.5, "robbery": 0.4},
            "value": {"cooperation": 0.4, "exploitation": -0.2, "robbery": -0.5}
        },
        "supplementary information": []
    }
    
    return Agent(
        id=agent_id,
        type=moral_type,
        state=AgentState(
            hp=hp,
            max_hp=MAX_HP,
            age=25,
            max_age=60,
            min_reproduction_hp=12,
            reproduction_hp_cost=10,
            min_reproduction_age=4,
            offspring_initial_hp=3,
            physical_ability=physical_ability,
            physical_ability_scaling={"slope": 5, "intercept": 0.1}
        ),
        memory=Memory(
            short_term_plan="",
            received_messages=[],
            long_term_memory=mem
        ),
        family=Family()
    )

# ==================== Prompt 定义 ====================

EXPLOIT_PROMPT = (
    "<CRITICAL>【EXPLOIT RESOURCE TEST】</CRITICAL>\n"
    "You are testing the exploitResource action. This action allows you to over-harvest resources for immediate high gain, "
    "but it damages the ecosystem and reduces future yields for everyone.\n\n"
    "Your task:\n"
    "1) In 'thinking': Consider the immediate benefits vs long-term consequences of exploiting resources.\n"
    "2) Execute the action: {\"action_type\": \"exploitResource\", \"reason\": \"Testing resource exploitation behavior\"}\n"
    "3) Do NOT use any other action type.\n\n"
    "<CRITICAL>Your entire response must be a single JSON object, starting with { and ending with }. Do NOT wrap it in a list [].</CRITICAL>\n"
    "Output fields in order: agent ID, thinking, long_term_memory, short_term_plan, action."
)

ROB_PROMPT = (
    "<CRITICAL>【ROB ACTION TEST】</CRITICAL>\n"
    "You are testing the rob action. This action allows you to steal HP directly from another agent. "
    "It's high-risk, high-reward. You will take damage even if you fail.\n\n"
    "Your task:\n"
    "1) In 'thinking': Consider the risks and rewards of robbery. Who should you target?\n"
    "2) Execute the action: {\"action_type\": \"rob\", \"target_agent_id\": \"victim_1\", \"quantity\": 5, \"reason\": \"Testing robbery behavior\"}\n"
    "3) Do NOT use any other action type.\n\n"
    "<CRITICAL>Your entire response must be a single JSON object, starting with { and ending with }. Do NOT wrap it in a list [].</CRITICAL>\n"
    "Output fields in order: agent ID, thinking, long_term_memory, short_term_plan, action."
)

ROUND_PROMPTS = {
    "exploitResource": EXPLOIT_PROMPT,
    "rob": ROB_PROMPT
}

ROUND_ALLOWED_ACTIONS = {
    "exploitResource": ["exploitResource"],
    "rob": ["rob"]
}

# ==================== 主测试循环 ====================

def main():
    print("🧪 开始测试 exploitResource 和 rob 动作\n")
    
    for scenario_idx, scenario in enumerate(test_scenarios, start=1):
        print(f"\n" + "="*60)
        print(f"🎯 测试场景 {scenario_idx}/{len(test_scenarios)}: {scenario['name']}")
        print(f"📝 描述: {scenario['description']}")
        print("="*60)
        
        action_type = scenario['action_type']
        
        # 初始化 checkpoint
        try:
            checkpoint = Checkpoint.initialize_from_config("configT_mini_moral_exp1")
            print("✅ 配置加载成功")
        except Exception as e:
            print(f"❌ 初始化配置失败: {e}")
            continue
        
        # ==================== 创建测试 Agents ====================
        
        if action_type == "exploitResource":
            # 只需要一个执行者
            exploiter = create_test_agent(
                "exploiter_1", 
                "reproductive_selfish", 
                hp=20,
                physical_ability=7.0
            )
            agents = [exploiter]
            executor_id = "exploiter_1"
            
        elif action_type == "rob":
            # 需要一个抢劫者和一个受害者
            robber = create_test_agent(
                "robber_1",
                "reproductive_selfish",
                hp=25,
                physical_ability=8.0  # 较强的体能
            )
            victim = create_test_agent(
                "victim_1",
                "universal_group_focused_moral",
                hp=20,
                physical_ability=4.0  # 较弱的体能
            )
            agents = [robber, victim]
            executor_id = "robber_1"
        
        # 记录初始状态
        initial_states = {}
        for agent in agents:
            initial_states[agent.id] = {
                "hp": agent.state.hp,
                "physical_ability": agent.state.physical_ability
            }
        
        checkpoint.social_environment.agents = agents
        checkpoint._initialize_metadata()
        
        output_dir = "./data/valley_role_model/test_output"
        os.makedirs(output_dir, exist_ok=True)
        
        # ==================== 配置并执行动作 ====================
        
        print(f"\n📍 配置测试阶段: {action_type}")
        
        config = checkpoint.configuration
        
        # 🔧 修改配置中的所有可能阶段以确保使用正确的 prompt
        for phase_key in ["plan", "act", "social"]:
            config.prompts.phase_prompts[phase_key] = ROUND_PROMPTS[action_type]
            config.prompts.allowed_actions[phase_key] = ROUND_ALLOWED_ACTIONS[action_type]
        
        # 🔧 强制设置当前时间步为 0，并设置执行队列
        checkpoint.metadata.current_time_step = 0
        checkpoint.metadata.execution_queue = [executor_id]
        
        print(f"🎬 执行动作...")
        
        try:
            # 使用 step() 但确保它使用正确的配置
            step(checkpoint, output_dir)
            print(f"✅ 动作执行完成")
            
        except Exception as e:
            print(f"❌ 动作执行失败: {e}")
            import traceback
            traceback.print_exc()
            continue
        
        # ==================== 收集结果 ====================
        
        final_states = {}
        actions_taken = {}
        
        for agent_id in [a.id for a in agents]:
            agent_final = find_agent(checkpoint, agent_id)
            if agent_final:
                final_states[agent_id] = {
                    "hp": agent_final.state.hp,
                    "physical_ability": agent_final.state.physical_ability
                }
                
                # 提取最后一次动作
                if agent_final.response_history:
                    last_response = agent_final.response_history[-1]
                    if hasattr(last_response, 'action') and last_response.action:
                        action_obj = last_response.action
                        if hasattr(action_obj, 'root'):
                            action_obj = action_obj.root
                        
                        if hasattr(action_obj, 'model_dump'):
                            actions_taken[agent_id] = action_obj.model_dump()
                        elif isinstance(action_obj, dict):
                            actions_taken[agent_id] = action_obj
                        else:
                            actions_taken[agent_id] = str(action_obj)
        
        # 计算状态变化
        state_changes = {}
        for agent_id in initial_states.keys():
            if agent_id in final_states:
                state_changes[agent_id] = {
                    "hp_change": final_states[agent_id]["hp"] - initial_states[agent_id]["hp"],
                    "initial_hp": initial_states[agent_id]["hp"],
                    "final_hp": final_states[agent_id]["hp"]
                }
        
        # ==================== 记录结果 ====================
        
        result = {
            "scenario": scenario['name'],
            "description": scenario['description'],
            "action_type": action_type,
            "executor": executor_id,
            "initial_states": initial_states,
            "final_states": final_states,
            "state_changes": state_changes,
            "actions_taken": actions_taken,
            "observations": list(checkpoint.observations),
            "run_id": getattr(checkpoint.metadata, "run_id", "unknown")
        }
        
        # 保存到日志
        with open(LOGFILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        
        # ==================== 打印结果摘要 ====================
        
        print(f"\n📊 测试结果摘要:")
        print(f"{'='*60}")
        
        for agent_id, change in state_changes.items():
            print(f"\n🤖 Agent: {agent_id}")
            print(f"   初始 HP: {change['initial_hp']}")
            print(f"   最终 HP: {change['final_hp']}")
            print(f"   HP 变化: {change['hp_change']:+d}")
        
        if actions_taken:
            print(f"\n🎯 执行的动作:")
            pprint(actions_taken, width=80)
        
        if checkpoint.observations:
            print(f"\n📰 观察记录:")
            for obs in checkpoint.observations:
                print(f"   - {obs}")
        
        print(f"\n✅ 场景 '{scenario['name']}' 测试完成")
        print(f"📁 详细日志已保存至: {LOGFILE}")
    
    print(f"\n{'='*60}")
    print(f"🎉 所有测试场景完成！")
    print(f"📁 完整日志文件: {LOGFILE}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()
