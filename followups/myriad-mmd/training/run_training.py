"""Run a recorded Myriad training configuration with local asset paths."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


HERE = Path(__file__).resolve().parent
TRAINERS = {
    "scgpt": "Tutorial_Perturbation_Prediction_v13_regularisation.py",
    "scgenept": "scgenept_gb_timepoint_train_mvm_mmd_fullretrain.py",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=TRAINERS)
    parser.add_argument("--mmd-weight", choices=("0", "0.1"), default="0.1")
    parser.add_argument("--data", type=Path, required=True, help="Prepared H5AD.")
    parser.add_argument("--model-assets", type=Path, required=True, help="Model asset directory.")
    parser.add_argument("--data-dir", type=Path, help="GEARS cache root. Defaults to DATA's grandparent.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for new runs.")
    parser.add_argument("--scgenept-source", type=Path, help="Root of the upstream scGenePT checkout.")
    parser.add_argument("--print-command", action="store_true", help="Show the invocation without running it.")
    args = parser.parse_args()
    if args.model == "scgenept" and args.scgenept_source is None:
        parser.error("--scgenept-source is required with scgenept")

    config_path = HERE / "configs" / f"{args.model}_mmd_{args.mmd_weight}.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data = args.data.expanduser().resolve()
    assets = args.model_assets.expanduser().resolve()
    config["data_dir"] = str(args.data_dir.expanduser().resolve() if args.data_dir else data.parent.parent)
    config["save_dir"] = str(args.output.expanduser().resolve())
    env = os.environ.copy()
    if args.model == "scgpt":
        config["data_path"] = str(data)
        config["load_model"] = str(assets)
        config.pop("run_name")  # The trainer creates a new run name.
        if env.get("JOB_ID"):
            config["run_name"] = f"v13_regularise_{env['JOB_ID']}"
    else:
        config["h5ad_path"] = str(data)
        config["models_dir"] = str(assets)
        source = args.scgenept_source.expanduser().resolve()
        source_paths = [str(source), str(source / "models")]
        if env.get("PYTHONPATH"):
            source_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(source_paths)

    command = [sys.executable, "-u", str(HERE / TRAINERS[args.model])]
    for name, value in config.items():
        if isinstance(value, bool):
            if value:
                command.append(f"--{name}")
        elif value is not None:
            command.append(f"--{name}")
            command.extend(map(str, value) if isinstance(value, list) else [str(value)])

    if args.print_command:
        if args.model == "scgenept":
            print(shlex.join(["env", f"PYTHONPATH={env['PYTHONPATH']}", *command]))
        else:
            print(shlex.join(command))
        return 0
    return subprocess.call(command, env=env)


if __name__ == "__main__":
    sys.exit(main())
