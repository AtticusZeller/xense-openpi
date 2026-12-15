import contextlib
from dataclasses import dataclass
import logging
from pathlib import Path

from lerobot.utils.robot_utils import get_logger
from xense_client import websocket_client_policy as _websocket_client_policy
from xense_harness.contracts import SessionLimits
from xense_harness.server import Transport
from xense_harness.server import create_server
from xense_harness.server import serve
from xense_harness.server import stdout_to_stderr
from xense_harness.session import RobotSession
from xense_harness.workspace import Workspace

import examples.bi_flexiv_rizon4_rt.main as _main
import examples.run_config as _run_config

logger = get_logger("BiFlexivRizon4RTHarness")


@dataclass
class HarnessArgs(_main.Args):
    transport: Transport = "stdio"
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8765
    workspace_root: str = "~/xense-harness-workspace"
    max_hz: float = 60.0
    max_job_steps: int = 3000
    max_obs_age_s: float = 10.0


def _reject_unsupported(args: HarnessArgs) -> None:
    unsupported = {
        "rtc_enabled": args.rtc_enabled,
        "action_hz": args.action_hz > 0,
        "pico4_intervention": args.pico4_intervention,
        "record": args.record,
        "subscribe": args.subscribe,
    }
    enabled = [name for name, on in unsupported.items() if on]
    if enabled:
        raise SystemExit(f"harness does not support: {', '.join(enabled)}. Disable them in the run file or CLI.")


def main(args: HarnessArgs) -> None:
    logging.basicConfig(level=logging.INFO)
    _reject_unsupported(args)
    robot_config = _main.build_robot_config(args)
    quiet = stdout_to_stderr() if args.transport == "stdio" else contextlib.nullcontext()
    with quiet:
        logger.info(_run_config.describe(args, HarnessArgs, _main.RUNS_DIR))
        policy = _websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
        metadata = policy.get_server_metadata()
        logger.info(f"Server metadata: {metadata}")
        base_environment, environment = _main.connect_environment(args, robot_config)
    session = RobotSession(
        environment,
        policy,
        Workspace.create(Path(args.workspace_root)),
        action_labels=_main.ACTION_LABELS,
        limits=SessionLimits(max_hz=args.max_hz, max_job_steps=args.max_job_steps, max_obs_age_s=args.max_obs_age_s),
    )
    logger.info(f"Agent workspace: {session.workspace.root}")
    try:
        serve(
            create_server(session, name="xense-bi-flexiv", metadata={"dry_run": args.dry_run, **metadata}),
            args.transport,
            host=args.mcp_host,
            port=args.mcp_port,
        )
    finally:
        with stdout_to_stderr() if args.transport == "stdio" else contextlib.nullcontext():
            session.close()
            base_environment.disconnect()


if __name__ == "__main__":
    main(_run_config.cli(main, HarnessArgs, _main.RUNS_DIR))
