# SwiftBar menu bar plugin for ANE Fieldfare Server

`ane-fieldfare.10s.sh` lets you start, stop, restart, monitor, and configure `ANEFieldfareServer` from the macOS menu bar using [SwiftBar](https://github.com/swiftbar/SwiftBar).

## Requirements

- [SwiftBar](https://github.com/swiftbar/SwiftBar)
- `curl` and `jq` (`brew install jq`)
- A built `ANEFieldfareServer` binary (`Scripts/build.sh`)

## Install

Copy `ane-fieldfare.10s.sh` into your SwiftBar plugins folder and make it executable:

```bash
cp extras/swiftbar/ane-fieldfare.10s.sh "/path/to/your/SwiftBar Plugins/"
chmod +x "/path/to/your/SwiftBar Plugins/ane-fieldfare.10s.sh"
```

On first run the script creates `.ane-fieldfare/config` beside itself with default settings (`FIELDFARE_DIR="$HOME/ane-fieldfare"`, port `9876`, backend `hybrid-ane`, fault policy `failover-metal`, drafter `auto`, context `65536`). Adjust `FIELDFARE_DIR` or `PORT` via **Settings -> Edit Settings File…** if your clone lives somewhere else.

## Menu features

- Status indicator (running / busy / stopped), active model ID, and `/v1` base URL copy button
- Start, Restart, and Stop controls
- **Clear Prompt Cache**, showing the space the saved prompt cache takes. It is safe while the server runs; the chat in the server's memory stays until the server stops or another chat replaces it
- **Settings** submenu: Backend (`hybrid-ane` / `metal`), Speculative Drafter (`auto` / `off`), ANE Fault Policy (`failover-metal` / `fail-closed`), Context Window (`16k` / `32k` / `64k` / `128k`), Log Full Prompts (`off` / `on`), Keep Prompt Cache Between Restarts (`on` / `off`), and Bind Address (`127.0.0.1` / `0.0.0.0`)
- Quick links to open `server.log` in Console, open `prompts.log` when prompt logging is enabled, or open the project folder
