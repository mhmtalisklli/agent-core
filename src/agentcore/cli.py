import argparse

from langgraph.checkpoint.postgres import PostgresSaver

from agentcore.settings import Settings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["setup-checkpoints"])
    parser.parse_args()
    settings = Settings()  # type: ignore[call-arg]
    with PostgresSaver.from_conn_string(settings.checkpoint_dsn) as saver:
        saver.setup()


if __name__ == "__main__":
    main()
