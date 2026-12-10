"""Independent process-group deadline guard; it outlives a killed controller."""
from __future__ import annotations

import argparse
import os
import signal
import time

from .storage import group_alive, timestamp


def terminate(identity: dict, grace: float) -> None:
    if not group_alive(identity["pid"]):
        return
    try:
        os.killpg(identity["pid"], signal.SIGTERM)
    except ProcessLookupError:
        return
    end = time.monotonic() + grace
    while group_alive(identity["pid"]) and time.monotonic() < end:
        time.sleep(min(.2, max(0, end - time.monotonic())))
    if group_alive(identity["pid"]):
        try:
            os.killpg(identity["pid"], signal.SIGKILL)
        except ProcessLookupError:
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--start-ticks", required=True)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--grace", type=float, required=True)
    args = parser.parse_args()
    identity = {"pid": args.pid, "start_ticks": args.start_ticks}
    deadline = timestamp(args.deadline)
    while group_alive(identity["pid"]):
        from .storage import alive

        if not alive(identity):
            return
        if time.time() >= deadline - args.grace:
            terminate(identity, max(0, deadline - time.time()))
            return
        time.sleep(min(1, max(.02, deadline - args.grace - time.time())))


if __name__ == "__main__":
    main()
