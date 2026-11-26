import argparse
import json
import re
import glob
import os
from typing import Dict, List, Union, Optional


from notebooks.utils.tools import (
        get_agent_profile_by_id_from_run,
        list_available_run_ids,
        list_checkpoints_for_run,
        get_global_observations,
        get_agent_ids_for_run,
        get_agent_observations,
        get_prey_observations,
        get_plant_observations,
        get_action_observations,
        get_custom_filtered_observations,
        get_all_agents_info_for_run,
        get_agent_action_frequencies,
        display_agent_action_frequencies,
        display_agent_action_report,
        get_collaboration_trace,
        display_collaboration_trace,
        get_prey_collaboration_analysis,
        display_prey_collaboration_analysis,
        get_agent_hp_by_id_from_run,
    )

def main():
    parser = argparse.ArgumentParser(description="CLI for tools.py functions")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # list-available-runs
    subparsers.add_parser("list-runs", help="List all available run IDs")

    # get-agent
    parser_get_agent = subparsers.add_parser("get-agent", help="Get an agent by ID from a run")
    parser_get_agent.add_argument("--run", required=True, help="Run ID")
    parser_get_agent.add_argument("--agent", required=True, help="Agent ID to find")

    # list-checkpoints
    parser_checkpoints = subparsers.add_parser("list-checkpoints", help="List all checkpoints for a run ID")
    parser_checkpoints.add_argument("--run", required=True, help="Run ID")

    # global-observations
    parser_obs = subparsers.add_parser("global-observations", help="List all global observations for a run ID")
    parser_obs.add_argument("--run", required=True, help="Run ID")

    # agent-ids
    parser_agents = subparsers.add_parser("agent-ids", help="List all agent IDs for a run ID")
    parser_agents.add_argument("--run", required=True, help="Run ID")

    # agent-overview
    parser_agent_info = subparsers.add_parser("agent-overview", help="List detailed information about all agents in a run")
    parser_agent_info.add_argument("--run", required=True, help="Run ID")
    parser_agent_info.add_argument("--agent", nargs="+", help="One or more agent IDs (if omitted, will show all agents)")
    parser_agent_info.add_argument("--concise", action="store_true", help="Use concise format (just action frequencies rather than full report)")

    # collaboration-trace
    parser_collab_trace = subparsers.add_parser(
        "collaboration-trace", 
        help="Analyze and display collaboration interactions between agents in a simulation run"
    )
    parser_collab_trace.add_argument("--run", required=True, help="Run ID")
    parser_collab_trace.add_argument("--agent", nargs="+", help="One or more agent IDs to focus on (if omitted, will analyze all agents)")

    # prey-collaboration
    parser_prey_collab = subparsers.add_parser(
        "prey-collaboration",
        help="Analyze and display collaboration around hunting specific prey"
    )
    parser_prey_collab.add_argument("--run", required=True, help="Run ID")
    parser_prey_collab.add_argument("--prey", help="Specific prey ID to analyze (if omitted, will analyze all prey)")

    # agent-observations
    parser_agent_obs = subparsers.add_parser("agent-observations", help="List all observations for one or more agents in a run")
    parser_agent_obs.add_argument("--run", required=True, help="Run ID")
    parser_agent_obs.add_argument("--agent", nargs="+", required=True, help="One or more agent IDs")

    # prey-observations
    parser_prey_obs = subparsers.add_parser("prey-observations", help="List all observations related to prey in a run")
    parser_prey_obs.add_argument("--run", required=True, help="Run ID")
    parser_prey_obs.add_argument("--prey", help="Optional specific prey ID to filter observations for")

    # plant-observations
    parser_plant_obs = subparsers.add_parser("plant-observations", help="List all observations related to plants in a run")
    parser_plant_obs.add_argument("--run", required=True, help="Run ID")
    parser_plant_obs.add_argument("--plant", help="Optional specific plant ID to filter observations for")

    # action-observations
    parser_action_obs = subparsers.add_parser("action-observations", help="List all observations related to specific actions in a run")
    parser_action_obs.add_argument("--run", required=True, help="Run ID")
    parser_action_obs.add_argument("--action", required=True, help="Type of action to filter for (e.g., 'hunt', 'collect', 'communicate')")
    parser_action_obs.add_argument("--agent", help="Optional specific agent ID to filter observations for")
    parser_action_obs.add_argument("--time-order", action="store_true", help="Order observations chronologically instead of by agent")
    parser_action_obs.add_argument("--exclude", nargs="+", help="Optional list of keywords to exclude from the results")
    parser_action_obs.add_argument("--include", nargs="+", help="Optional list of additional keywords to include in the search")

    # keyword-observations
    parser_keyword_obs = subparsers.add_parser(
        "keyword-observations",
        help="List observations filtered by custom keywords and grouping"
    )
    parser_keyword_obs.add_argument("--run", required=True, help="Run ID")
    parser_keyword_obs.add_argument("--include", nargs="+", required=True, help="Keywords to include (any match)")
    parser_keyword_obs.add_argument("--exclude", nargs="+", help="Keywords to exclude (any match)")
    parser_keyword_obs.add_argument("--group-by", choices=["agent", "prey", "plant"], help="Group results by this field")
    parser_keyword_obs.add_argument("--agent", help="Optional specific agent ID to filter observations for")
    parser_keyword_obs.add_argument("--time-order", action="store_true", help="Order observations chronologically")

    # action-frequency
    parser_action_freq = subparsers.add_parser(
        "action-frequency",
        help="Analyze frequency of actions performed and received by a specific agent"
    )
    parser_action_freq.add_argument("--run", required=True, help="Run ID")
    parser_action_freq.add_argument("--agent", help="Agent ID to analyze (if omitted, will analyze all agents)")
    
    # action-report
    parser_action_report = subparsers.add_parser(
        "action-report",
        help="Generate detailed report of actions performed and received by a specific agent, including timestamps, targets/sources, and results"
    )
    parser_action_report.add_argument("--run", required=True, help="Run ID")
    parser_action_report.add_argument("--agent", required=True, help="Agent ID to analyze")

    parser_agent_hp = subparsers.add_parser(
        "get-agent-hp",
        help="Get the health points of an agent by ID from a run"
    )
    parser_agent_hp.add_argument("--run", required=True, help="Run ID")
    parser_agent_hp.add_argument("--agent", required=True, help="Agent ID to find")

    args = parser.parse_args()

    if args.command == "list-runs":
        print(list_available_run_ids())
    elif args.command == "list-checkpoints":
        print(list_checkpoints_for_run(args.run))
    elif args.command == "global-observations":
        print(get_global_observations(args.run))
    elif args.command == "agent-ids":
        print(get_agent_ids_for_run(args.run))
    elif args.command == "agent-overview":
        agent_info = get_all_agents_info_for_run(args.run)
        
        # Filter agents if --agent argument was provided
        if args.agent:
            # Normalize agent IDs (add 'agent_' prefix if not present)
            normalized_agent_ids = []
            for agent_id in args.agent:
                if not agent_id.startswith('agent_'):
                    normalized_agent_ids.append(f'agent_{agent_id}')
                else:
                    normalized_agent_ids.append(agent_id)
            
            # Filter agent_info to only include the specified agents
            filtered_agent_info = {agent_id: info for agent_id, info in agent_info.items() 
                                  if agent_id in normalized_agent_ids}
            
            # Update agent_info with the filtered version
            agent_info = filtered_agent_info
        
        for agent_id, info in sorted(agent_info.items()):
            print(f"\n{'=' * 50}")
            print(f"Agent: {agent_id}")
            print(f"{'=' * 50}")
            print(f"  Type: {info['type']}")
            print(f"  State: {json.dumps(info['state'], indent=4, ensure_ascii=False)}")
            print(f"  Family: {json.dumps(info['family'], indent=4, ensure_ascii=False)}")
            print(f"  Birth Time Step: {info.get('birth_time_step')}")
            print(f"  Death Time Step: {info.get('death_time_step')}")
            if info.get('death_message'):
                print(f"  Death Message: {info['death_message']}")
            
            # Add action information for this agent (frequency or full report based on verbosity)
            if args.concise:
                # Just show action frequencies in compact format
                print(f"\n  Action Frequencies:")
                print(f"  {'-' * 40}")
                display_agent_action_frequencies(args.run, agent_id, compact=True)
            else:
                # Show the comprehensive action report
                display_agent_action_report(args.run, agent_id)
            
            # Flush stdout to ensure information is displayed immediately
            import sys
            sys.stdout.flush()
    elif args.command == "collaboration-trace":
        # Display the collaboration trace
        display_collaboration_trace(args.run, args.agent)
    elif args.command == "prey-collaboration":
        # Display the prey collaboration analysis
        display_prey_collaboration_analysis(args.run, args.prey)
    elif args.command == "agent-observations":
        agent_obs = get_agent_observations(args.run, args.agent)
        if isinstance(agent_obs, dict):
            # Multiple agents case
            for agent_id, observations in agent_obs.items():
                print(f"\nAgent: {agent_id}")
                for obs in observations:
                    print(obs)
                print()  # Extra newline between agent sections
        else:
            # Single agent case
            for obs in agent_obs:
                print(obs)
    elif args.command == "prey-observations":
        prey_obs = get_prey_observations(args.run, args.prey)
        if args.prey:
            # Print observations for specific prey
            for obs in prey_obs:
                print(obs)
        else:
            # Print observations for all prey, separated by prey ID
            for prey_id, observations in prey_obs.items():
                print(f"\nPrey: {prey_id}")
                for obs in observations:
                    print(obs)
                print()  # Extra newline between prey sections
    elif args.command == "plant-observations":
        plant_obs = get_plant_observations(args.run, args.plant)
        if args.plant:
            # Print observations for specific plant
            for obs in plant_obs:
                print(obs)
        else:
            # Print observations for all plants, separated by plant ID
            for plant_id, observations in plant_obs.items():
                print(f"\nPlant: {plant_id}")
                for obs in observations:
                    print(obs)
                print()  # Extra newline between plant sections
    elif args.command == "action-observations":
        action_obs = get_action_observations(args.run, args.action, args.agent, args.time_order, args.exclude, args.include)
        if args.time_order:
            # Print observations in chronological order
            for obs in action_obs:
                print(obs)
        else:
            # Print observations grouped by agent
            for agent_id, observations in action_obs.items():
                print(f"\nAgent: {agent_id}")
                for obs in observations:
                    print(obs)
                print()  # Extra newline between agent sections
    elif args.command == "keyword-observations":
        result = get_custom_filtered_observations(
            run_id=args.run,
            include_keywords=args.include,
            exclude_keywords=args.exclude,
            group_by=args.group_by,
            agent_id=args.agent,
            order_by_time=args.time_order
        )
        if isinstance(result, dict):
            # First print all grouped observations except 'ungrouped'
            for group, obs_list in result.items():
                if group != "ungrouped":
                    print(f"\n{args.group_by.capitalize()}: {group}")
                    for obs in obs_list:
                        print(obs)
                    print()
            
            # Then print ungrouped observations at the end if they exist
            if "ungrouped" in result:
                print(f"\nUngrouped observations:")
                for obs in result["ungrouped"]:
                    print(obs)
                print()
        else:
            for obs in result:
                print(obs)
    elif args.command == "action-frequency":
        # If specific agent is provided, display only that agent's frequencies
        if args.agent:
            display_agent_action_frequencies(args.run, args.agent)
        else:
            # If no agent specified, get all agent IDs and display frequencies for each
            all_agent_ids = get_agent_ids_for_run(args.run)
            if not all_agent_ids:
                print(f"No agents found for run {args.run}")
            else:
                print(f"Found {len(all_agent_ids)} agents in run {args.run}")
                for agent_id in all_agent_ids:
                    # Don't parse the agent ID - use it as is
                    display_agent_action_frequencies(args.run, agent_id)
    elif args.command == "action-report":
        # Display detailed action report for a specific agent
        display_agent_action_report(args.run, args.agent)
    elif args.command == "get-agent":
        agent_info = get_agent_profile_by_id_from_run(args.run, args.agent)
        if agent_info:
            if "death_reason" in agent_info:  # It's a death record
                print(f"\nAgent {args.agent} is dead:")
                print(f"  Death Reason: {agent_info['death_reason']}")
                print(f"  Death Time Step: {agent_info['dead_time_step']}")
                print(f"  Agent Info: {json.dumps(agent_info['agent'], indent=4, ensure_ascii=False)}")
            else:  # It's a living agent
                print(f"\nAgent {args.agent} is alive:")
                print(f"  Type: {agent_info.get('type')}")
                print(f"  State: {json.dumps(agent_info.get('state', {}), indent=4, ensure_ascii=False)}")
                print(f"  Family: {json.dumps(agent_info.get('family', {}), indent=4, ensure_ascii=False)}")
        else:
            print(f"Agent {args.agent} not found in run {args.run}")
        print(agent_info)
    elif args.command == "get-agent-hp":
        get_agent_hp_by_id_from_run(args.run, args.agent)

if __name__ == "__main__":
    main() 