"""Launch the matched E-Core RGB objective queue or one isolated arm worker."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from deploy.training.train.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--worker", choices=("rgb_no_swd", "no_gan", "no_gss", "no_moments", "latent_only"))
    args = parser.parse_args()
    config = load_config(args.config)

    if args.worker is None:
        from deploy.training.run import queue

        queue(config, args.config)
        return

    from deploy.training.run import resolved
    from deploy.training.snapshot import activate, write
    from deploy.training.engine import train

    source, bundle, vgg, output = map(resolved, (config.source, config.bundle, config.vgg, config.output))
    activate(source)
    provenance = {"config": asdict(config), "arm": args.worker, "source": str(source)}
    train(
        asdict(config), args.worker, output, bundle, vgg, provenance,
        resume=config.resume_arm == args.worker,
    )
    write(output / "status.json", {"state": "worker_complete", "arm": args.worker})


if __name__ == "__main__":
    main()
