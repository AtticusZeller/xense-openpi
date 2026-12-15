import os
import sys
import tempfile

from xense_harness.server import create_server
from xense_harness.server import serve
from xense_harness.server import stdout_to_stderr

from fakes import FakeEnv
from fakes import make_session


class NoisyEnv(FakeEnv):
    def apply_action(self, action: dict) -> None:
        os.write(1, b"spdlog-style noise on fd 1\n")
        super().apply_action(action)


def main() -> None:
    from pathlib import Path

    with stdout_to_stderr():
        os.write(1, b"noise during robot setup\n")
        print("python print during setup")
        session, _, _ = make_session(Path(tempfile.mkdtemp()), env=NoisyEnv())
    serve(create_server(session), "stdio")


if __name__ == "__main__":
    sys.exit(main())
