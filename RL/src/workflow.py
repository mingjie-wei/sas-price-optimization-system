"""Run one stage: python -m RL.src.workflow prepare|collect|cql|dqn|evaluate."""

import argparse
import json

from RL.src.common import config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["prepare", "collect", "cql", "dqn", "evaluate"]
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    c = config(args.config)
    if args.stage == "prepare":
        from RL.src.data import prepare

        print(json.dumps(prepare(args.run, c), indent=2))
    elif args.stage == "collect":
        from RL.src.data import collect

        print(json.dumps(collect(args.run, c), indent=2))
    elif args.stage in ("cql", "dqn"):
        from RL.src.training import train

        train(args.run, c, args.stage, args.device)
    else:
        from RL.src.evaluation import final_evaluate

        print(final_evaluate(args.run, c, args.device).to_string(index=False))


if __name__ == "__main__":
    main()
