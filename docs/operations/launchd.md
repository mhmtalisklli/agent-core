# Optional macOS login-time service

Run `setup` and validate manual start, status, and stop first. To generate a LaunchAgent
template (which is not installed or activated by AgentCore):

```sh
uv run --locked python -m agentcore.local.cli launchd-template > .agentcore/local.agentcore.plist
```

Review the executable path, working directory, log paths and local user configuration.
For opt-in activation, first stop the manually managed service, then run:

```sh
mkdir -p "$HOME/Library/LaunchAgents"
cp .agentcore/local.agentcore.plist "$HOME/Library/LaunchAgents/local.agentcore.plist"
launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/local.agentcore.plist"
```

Disable it with `launchctl bootout "gui/$(id -u)/local.agentcore"` and remove the installed
plist if desired. Use the local AgentCore stop command for its dedicated PostgreSQL cluster.
The LaunchAgent uses login-time startup. After reboot it starts on user login if still
enabled. Sleep suspends local processing, logout ends the user LaunchAgent, and a powered-off
host cannot poll. This template does not change power settings or start a system daemon.
