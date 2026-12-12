# OpenClaw Talk with a local Sophon

[OpenClaw](https://github.com/openclaw/openclaw) Talk can use Sophon's OpenAI Realtime face (`/v1/realtime`) as its voice. Sophon listens, takes turns and speaks. When the caller asks for something that needs OpenClaw (calendar, mail, files, the web), Sophon calls OpenClaw's `openclaw_agent_consult` tool, and OpenClaw's agent does the work and hands back the answer to speak.

Tested with OpenClaw 2026.11.12 and the 32B Flash 4-bit build on a Mac Studio (M5 Max, 128 GB): scripted Realtime sessions, and two Talk sessions with a human voice and headphones, one from OpenClaw's browser client (Control UI) on a phone and one from the OpenClaw iOS app. In both, a calendar question was handed to OpenClaw's agent and the answer spoken. The GPU engines speak the same protocol but were not tested with OpenClaw, and their plugins still ask for tool calls with the lead-in wording that the Mac build changed in #31 (see #32).

## What you need

- **Model:** the v1 32B build. The 4B builds don't call tools (see the README and #20), and without tool calls Talk has no agent behind it. v2 isn't covered here yet, neither its MLX build nor the GPU release.
- **A Mac:** Apple silicon, macOS 14 or later, at least 32 GB of unified memory (36 GB or more recommended), and about 30 GB of free disk. The model uses about 24 to 26 GB while it is loaded, for as long as the gateway runs, not only during a call. Don't run it beside another large local model unless the memory adds up.
- **OpenClaw:** a running OpenClaw gateway that can reach the Mac over the network (a LAN or a VPN such as Tailscale), and Talk working from OpenClaw's browser client (Control UI).
- **Sophon code:** `main` at 174fb6b (10 Dec 2026) or later. It has the Mac tool calling, the Mac Live adapter and the Realtime-face fixes this page relies on.

## 1. Install Sophon on the Mac

```bash
git clone https://github.com/adventists-ai/sophon-realtime.git && cd sophon-realtime
bash mac/install.sh              # the 32B is the default; about 24 GB download, resumable
~/sophon-mac/.venv/bin/hf download mlx-community/Qwen3-ASR-0.6B-8bit    # the gateway's transcript model, once
```

## 2. Start the Realtime gateway with a key

```bash
( umask 077; mkdir -p ~/.config/sophon && openssl rand -hex 32 > ~/.config/sophon/realtime.keys )   # one key per line, private
LIVE_HOST=<this Mac's LAN or VPN address> LIVE_PORT=8780 \
SOPHON_LIVE_REALTIME_KEYS_FILE=$HOME/.config/sophon/realtime.keys \
SOPHON_LIVE_TOOL_TIMEOUT=180 \
bash mac/start_live.sh
```

- `LIVE_HOST` must name an address the OpenClaw gateway can reach. The default is 127.0.0.1. Don't use 0.0.0.0 on a shared network.
- The connection is plain `ws://`, so the key and the audio cross the network unencrypted. Use it only on a network you trust, or over an encrypted link such as Tailscale/WireGuard.
- Loading the model takes a few seconds to a minute (6 to 16 s on an M5 Max). Wait for `/health` before starting Talk.
- `SOPHON_LIVE_REALTIME_KEYS_FILE` requires `Authorization: Bearer <key>` on `/v1/realtime`. To also require it on the GPT-Live path (`/v1/live/sessions`), export the same key as `SOPHON_LIVE_API_KEYS` (comma-separated). Otherwise that path is open to anyone who can reach the port.
- `SOPHON_LIVE_TOOL_TIMEOUT` is how long Sophon waits for OpenClaw's answer to a consult (default 120 s). Agent work can take longer.
- Check it: `curl -s http://<sophon-host>:8780/health`.

## 3. Point OpenClaw Talk at Sophon

Before you change anything, note two side effects:
- `transport: "gateway-relay"` also moves the OpenClaw iOS app's realtime Talk onto the Gateway relay, and so onto Sophon (tested: the iOS app's Talk reached Sophon and its consult worked).
- Apple Watch Talk may stop working while this is set.

Save your current Talk settings so you can go back: `openclaw config get talk.realtime > talk-realtime-before.json`.

Give OpenClaw the key. On a macOS gateway host the tested way is a keychain item, read by OpenClaw itself:
`security add-generic-password -s sophon-realtime -a openclaw -w` (paste the key when asked). Then use `apiKey: "keychain:sophon-realtime:openclaw"` below. Elsewhere, use one of OpenClaw's SecretRefs, for example an environment variable: `apiKey: { source: "env", provider: "default", id: "SOPHON_REALTIME_KEY" }` (that form follows OpenClaw's documented SecretRef shape but was not tested with Sophon). Then patch OpenClaw's config:

```json5
// sophon-talk.json5
{
  talk: {
    realtime: {
      provider: "openai",
      mode: "realtime",
      transport: "gateway-relay",        // OpenClaw's gateway opens the websocket to Sophon and relays the audio
      brain: "agent-consult",            // tool calls go to OpenClaw's agent
      model: "gpt-realtime-2.1",         // any non-GPT-Live name; Sophon ignores it
      providers: {
        openai: {
          baseUrl: "ws://<sophon-host>:8780/v1/realtime",
          apiKey: "keychain:sophon-realtime:openclaw",   // or a SecretRef, see above
          model: "gpt-realtime-2.1",
          speakerVoice: "alloy",         // Sophon speaks with the voice it was loaded with
        },
      },
    },
  },
}
```

```bash
openclaw config patch --file sophon-talk.json5 --dry-run    # check
openclaw config patch --file sophon-talk.json5
```

- New Talk sessions pick this up without a gateway restart (`talk.realtime` keys reload live; a session started a minute after the change used Sophon).
- Set an `apiKey` that is only for Sophon. Without one, OpenClaw would send its OpenAI key to the Sophon endpoint.
- Keep `talk.realtime.consultRouting` unset (or `provider-direct`). `force-agent-consult` relies on text items, which Sophon doesn't feed to the model.
- A GPT-Live model name together with `baseUrl` is refused. Use a GA name as above.
- To go back: restore the saved values with `openclaw config patch` (the `talk.realtime` block from `talk-realtime-before.json`), or set `transport` and `model` back by hand.

## 4. First test

1. Use headphones. The relay path has no echo cancellation, so with speakers Sophon can hear itself and interrupt.
2. Close other OpenClaw clients that might open Talk (Sophon holds one conversation at a time).
3. In the Control UI, start Talk and say "Hi, how are you?". Sophon should answer directly, with no tool call.
4. Ask "What's on my calendar tomorrow?". After about a second (the first call after a start can take about 4 s), Sophon calls the consult. It is silent while OpenClaw's agent works, then speaks the answer.
5. End Talk.

## Limits

- One conversation at a time. The language (`LANG_`, English by default) and the voice are fixed when the gateway starts.
- No spoken "let me check" while a consult runs: the call comes first, then silence until the answer. With real agent work that silence can be long (about 26 s in our test).
- The first reply after the model is loaded is slower (4.3 s in our test, against about 0.5 s afterwards).
- The transcript OpenClaw shows is Sophon's own speech recognition.
- Restarting the gateway mid-call ends the call.
- The memory stays in use while the gateway runs: start it for a session and stop it afterwards if the Mac has other work.
- Not tested: speakers instead of headphones, the macOS app, Apple Watch, Android, Chinese, and the GPU engines with OpenClaw.

## Troubleshooting

| What you see | Likely cause | What to do |
|---|---|---|
| Sophon says "Let me check that." and nothing happens | old tool wording (the model ends its turn after the phrase) | update to current `main`; don't set `SOPHON_TOOL_STYLE=leadin` |
| Talk won't connect: 401 | key missing or different | the same key in `realtime.keys` and in OpenClaw's `apiKey` |
| Talk won't connect: 403 | an Origin header Sophon doesn't allow | OpenClaw's relay sends none; if a client does, set `SOPHON_LIVE_ALLOW_ORIGINS` to that exact origin |
| The first answer takes several seconds | the first reply after loading the model warms it up | expected; later replies start in about half a second |
| Long silence after a question | Sophon has called OpenClaw's agent and is waiting for it | expected; the answer follows when the agent is done (no filler is spoken) |
| Talk won't connect at all | gateway not running, wrong `LIVE_HOST`, or a firewall | `curl http://<sophon-host>:8780/health` from the OpenClaw host |
| Session refused while another is open | one conversation at a time | close the other client (a phone app can hold it) |
| The answer after a long consult never comes | consult took longer than the tool timeout | raise `SOPHON_LIVE_TOOL_TIMEOUT` |
| Sophon keeps talking after you interrupt | missing Realtime-face fixes | update to current `main` |
| Start fails offline looking for a model | transcript model not downloaded | run the `hf download` line from step 1 once |
| No tool calls at all | the 4B build | use the 32B |
