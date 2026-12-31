# VRChat AI Player

[简体中文](README.md) · **English**

Talk to an AI character in VRChat from a second desktop client on the same Windows PC. The character hears the room through its own game client, decides when to reply and can speak, display a chat bubble and move. Optional vision lets it look at a scene and remember a photo you ask it to save.

**[Download Beta 2 for Windows](https://github.com/LyraADHLS/VRChat-AI-Player/releases/tag/v0.1.0-beta.2)** · The same ZIP includes both languages. After setup, open both profiles, join the same instance and unmute the AI microphone.

| Language | Play in VRChat | Chat without the game |
| --- | --- | --- |
| English | `VRChat-EN.bat` | `AI-EN.bat` |
| Your configured language (Chinese by default) | `VRChat.bat` | `AI.bat` |

The English shortcuts select English for the console, captions and speech for that session. Your settings stay unchanged. Both chat modes use your configured model service for real conversations. Try the [offline demo](#try-it-without-a-key) first if you prefer.

[Install](#install-on-windows) · [Two accounts](#open-two-vrchat-clients) · [Audio](#route-the-audio) · [First conversation](#check-the-connection) · [Avatar](#connect-an-avatar) · [Photos](#vision-and-memory) · [Troubleshooting](#troubleshooting) · [License](#license)

> **Free to download and share.** Resale, paid downloads and paid bundles require prior written permission. See the [license](LICENSE).

<details>
<summary>Optional setup instructions for an AI assistant</summary>

```text
Read README.en.md, config.toml and VRChat.bat in this folder. Identify the version,
check Python and the process audio helper, and walk me through Windows setup.
Preserve existing settings. Leave API keys for me to enter and never display them.
Check that profile 0 runs the AI and profile 1 is mine. Only the AI's synthesized
voice should reach B1. Tell me what to set in VCC, Windows, Banana and each game
client, and how to test each step. Do not launch the game or transmit audio for me.
```

</details>

## Install on Windows

For the two-client setup, use Windows x64, two VRChat accounts, 64-bit Python 3.11 or later (3.12 or 3.13 recommended), [VRChat Creator Companion](https://vcc.docs.vrchat.com/) and [Voicemeeter Banana](https://vb-audio.com/Voicemeeter/banana.htm). Add Python to PATH during installation. Restart Windows after installing Banana. Have a streaming chat model and its API key ready.

1. **Choose one download.** For the simplest setup, open [Beta 2](https://github.com/LyraADHLS/VRChat-AI-Player/releases/tag/v0.1.0-beta.2), download the asset ending in `windows-x64-dual.zip` and extract it to a writable folder such as `D:\VRC-AI`. It includes the audio capture helper. GitHub's **Source code** archives and Git checkouts require the [source step below](#run-the-current-source).
2. **Open PowerShell in the folder containing `VRChat.bat`** and run `.\VRChat-EN.bat --setup`. This creates a Python environment in `.venv`, installs dependencies, downloads the local SenseVoice speech model (about 156 MiB) and creates `secret.toml` if missing. It exits without launching a game or changing microphones.
3. **Set the key.** Open `secret.toml` and paste your key between the quotes in `Your_key`. The default provider is DeepSeek. You can also use the environment variable named by `[llm].api_key_env`. For another compatible streaming service, check `base_url`, `model_main` and `model_fast` in `[llm]`.
4. **Keep personal settings separate.** If you want to edit the defaults, copy [config.toml](config.toml) to `config.local.toml` once. The local file replaces the entire base file. Edit the existing sections in the active file and keep a backup when upgrading. Never share your keys, personal settings, voice profiles, logs or memory database.

### Use English in Beta 2

Double-click `VRChat-EN.bat` after setup. With the default Windows SAPI settings, the launcher selects an installed English voice. If no English voice is available, captions still work. Some diagnostics and advanced guides are in Chinese.

If your earlier Beta 2 download lacks the English launchers, get the updated ZIP above and extract it to a new folder. Keep the old folder until you have transferred any personal settings you need.

<details>
<summary>Check or change the English voice</summary>

List the voices available to the app after setup.

```powershell
.\.venv\Scripts\python.exe -m aiplayer --list-tts-voices
```

For automatic selection, keep `provider = "sapi"` and `voice = ""` in `[tts]`. To choose a specific voice, set `voice` to its exact name from the list, such as `"Microsoft Zira Desktop"`. An explicit voice takes priority. If no English SAPI voice is listed, install one in Windows and check again.

Test speech locally on your default playback device.

```powershell
.\.venv\Scripts\python.exe -m aiplayer --display-lang en --speech-lang en --local-tts --tts-test "Hello, can you hear me?"
```

</details>

### Run the current source

Skip this step if you downloaded the Windows dual-client ZIP. For a source checkout, [build the audio helper](docs/process-audio.md#building-the-helper) with the .NET 10 SDK before running setup. Alternatively, copy just the helper from the Beta 2 Windows ZIP to the same relative path under your new source folder.

```text
tools\ProcessAudioCapture\publish\process-audio-capture.exe
```

Then follow the [setup steps](#install-on-windows) above. The optional flags `--display-lang en` and `--speech-lang en` override the defaults for one session. The recognition model detects the language of incoming speech independently.

### Try it without a key

In the project folder, run the following from PowerShell. This demo uses scripted responses, sends no OSC packets, records no audio and leaves long-term memory alone.

```powershell
python -m pip install psutil
python -m aiplayer --display-lang en --speech-lang en --demo --chat --dry-run --local-tts --no-tts --no-stt --no-vision
```

Type `Hello!`, wait for the reply and type `/quit`. For a real text conversation without the game, finish the key setup and use the chat launcher in the table at the top. Local chat sends prompts to your configured service and can use local memory.

## Open two VRChat clients

A **profile** is a numbered VRChat sign-in. Each profile can remember a different account. In **VCC → Tools → [VRC Quick Launcher](https://vcc.docs.vrchat.com/tools/vrc-quick-launcher/) → Profiles**, add the missing rows with **Add profile**. The description is just a label. Check the actual signed-in accounts, especially profile 0.

| Profile | Sign in as | Microphone | What the app uses |
| --- | --- | --- | --- |
| 0 | AI | `Voicemeeter Out B1`, unmuted | Game audio for recognition, OSC for chat and movement, optional window capture |
| 1 | You | Physical microphone | Your game audio goes to your headphones |

Launch profile 0 first. Enable OSC and Chatbox in that client. Launch profile 1 and sign in to your own account. Check each microphone while both windows are open. Join the same private instance for the first test.

<details>
<summary>Manual launch options and optional two-client startup</summary>

If you supply launch arguments yourself, give the clients separate OSC ports.

| Client | Arguments |
| --- | --- |
| AI | `--profile=0 --osc=9000:127.0.0.1:9001` |
| Player | `--profile=1 --osc=9002:127.0.0.1:9003` |

Once both logins and microphones work, you can launch both profiles from Quick Launcher with **Launch all selected**. Another option is to close both games and run the following, replacing the path with your own.

```powershell
.\VRChat-EN.bat --dual "D:\SteamLibrary\steamapps\common\VRChat\launch.exe"
```

This option changes VRChat's shared desktop microphone preference as it launches each client, checks the game logs and leaves the player microphone selected on success. It starts the AI too. Run it only once.

</details>

## Route the audio

**B1 is the AI's virtual microphone.** Each input strip has a B1 button that sends sound to it. The B1 master fader controls the level. Leave it unmuted at 0 dB. Only the AI's synthesized speech should reach B1.

```text
AI speech → Voicemeeter Input → VAIO strip → B1 → AI microphone
Both games → Voicemeeter AUX Input → no direct output from AUX
Profile 0 game audio → process capture → speech recognition
Profile 1 game audio → process capture → audio monitor → headphones
Your physical microphone → profile 1
```

1. In Windows Sound settings, keep your headphones as the default output and your physical microphone as the default input. In Banana, set **Hardware Out → A1** to your headphones. The A1 button on each strip controls whether that strip plays there.
2. In Banana, use **Menu → Save Settings** to back up your mix. You can set the buttons manually using the table below or use **Menu → Load Settings** with [the dual-client preset](presets/Voicemeeter-Banana-Dual.xml). The preset changes five strips, disables all sends on the three hardware inputs and sets B1 to 0 dB. If you already use a streaming mix, manual setup is safer. Recheck A1 and the buttons after import.
3. With both games running, open **Windows Settings → System → Sound → Volume mixer**. Set every VRChat output shown to **Voicemeeter AUX Input**. Leave the game volume on. Keep the app's `[tts].output_device` set to **Voicemeeter Input**.
4. Select the microphones in the table above inside each game. The Banana preset covers only Banana. It cannot choose devices in Windows or VRChat.

| Banana input strip | Buttons |
| --- | --- |
| Voicemeeter VAIO, receiving AI speech | B1 on. A1, A2, A3 and B2 off. Leave VAIO unmuted. |
| Voicemeeter AUX, receiving both games | A1, A2, A3, B1 and B2 off. |
| Hardware inputs, including your microphone | B1 off. |

The monitor forwards the player client's audio by process ID. With the AI app closed, this routing can leave the game silent. **For solo play**, switch VRChat playback back to the Windows default in Volume mixer. Restore AUX next time you use both clients. [Process audio details](docs/process-audio.md)

## Check the connection

Start with an ordinary desktop avatar. Once both clients are in the same instance, double-click `VRChat-EN.bat`.

1. Type a short message in the terminal. Look for a reply in the terminal and a chat bubble over the AI.
2. Listen from the player client. The AI's microphone indicator should respond while it speaks. Local headphone playback alone cannot confirm what other players hear.
3. Speak through your own client. Look for `[heard-audio]` in the terminal. The AI can choose to listen without replying to every line.
4. Ask the character to turn in an open area. Use `/quit` in the terminal to stop the AI.

### Customize the character and voice

- In `[identity]`, choose `name` and optional `aliases`. Edit [persona.md](aiplayer/brain/persona.md) in English to set a personality and speaking style. Restart the AI to load changes.
- For different caption and voice languages, set `display` and `speech` separately in `[language]` and launch via the regular batch file. Supported codes are `en`, `zh` and `ja`. Choose a voice that can speak the requested language.
- Windows SAPI uses installed voices. For Edge TTS, install [the Edge dependencies](requirements-edge.txt) and select an appropriate voice. [GPT-SoVITS](docs/gpt-sovits-local.md) requires its own service, reference recording and matching transcript. Compatible cloud speech services need their endpoint, model, voice and key.
- On the default 16 kHz input, [Silero VAD](https://github.com/snakers4/silero-vad/releases/tag/v6.3) detects speech before SenseVoice transcribes it. The setup script installs both models. If upgrading from an older build, run `Setup_STT.bat` once to add the detector (about 2 MiB). Other sample rates, a missing or invalid detector, and `vad_model = ""` in `[stt]` use the original energy threshold.
- Optional local speaker recognition requires a matching speaker model in `[stt].speaker_model`. With permission, use `/speaker 1 Alex` to name Voice 1 and `/speaker forget Alex` to remove that binding. Treat matches as estimates, especially with overlapping voices. [Speaker settings and memory scopes](docs/attention-and-reflection.md)

## Connect an avatar

The default [desktop profile](avatar_profiles/desktop.toml) supports locomotion and turning. Individual joints need controls on the avatar. The download contains no avatar models.

1. With OSC enabled, select the avatar and open its JSON under `%USERPROFILE%\AppData\LocalLow\VRChat\VRChat\OSC\<user>\Avatars\`. Check `parameters`, `input.address` and `input.type`. An output-only entry provides feedback. Verify what each writable control moves, its neutral value and direction.
2. If a control is missing and you can edit the Unity project, add matching Animator and Expression Parameters, connect the animation or Blend Tree and use **Build & Test**. Enable synchronization for controls other players need to see. Test a copy before updating the uploaded avatar.
3. Copy [the example profile](avatar_profiles/example.toml) to `.local/avatars/my_avatar.toml`. Replace example names with the verified parameters, remove unused mappings and enable only connected capabilities. Set `profile_file = ".local/avatars/my_avatar.toml"` in `[avatar]`. If `.local/vrchat-avatar-profile.txt` exists, the game launcher gives that selection priority.
4. Restart the AI and check the profile name in the terminal. Try a single axis, return to neutral, then test a sequence from both clients. The language model interprets English requests such as “Wave your right hand.” The available motions depend on the mapped controls. Precise hand contact needs calibration. An OSC send alone cannot confirm a pose on the other screen.

[Avatar setup](docs/avatar-action-guide.md) · [Profile fields](avatar_profiles/README.md) · [Motion reference](docs/avatar-actions.md)

## Vision and memory

Vision is off by default. For on-demand vision, set `enabled = true` in `[vision]`, select a compatible image model for direct mode or configure a local vision service, then rerun setup. A live look captures a frame from the AI window. Direct mode sends the frame to the configured model.

With vision and local memory enabled, type **“Save this scene.”** in the terminal. For the previous frame, say **“Save the previous screenshot.”** Saving starts a separate caption request. You can also ask the AI to look first, then use these terminal commands.

| Command | Purpose |
| --- | --- |
| `/photo save First visit to the lake` | Save the most recent frame with a note. |
| `/photo list` | List local photos and captions. |
| `/photo ask 1 What was near the water?` | Ask about a specific saved photo. |
| `/photo self LEFT,TOP,RIGHT,BOTTOM NOTE` | Save a crop for the current avatar ID. Replace the four coordinates with pixel values. |
| `/photo forget 1` | Delete that photo from local memory. |

Leave `[memory].photo_speaker` empty for console-only access to ordinary photos. Setting it to an enrolled name allows matching speech to request saving and recall. Voice recognition can make mistakes. Ask permission before keeping images of other players. [Vision and photo details](docs/visual-perception.md)

Game transcripts, events and selected memories may be sent to the configured provider. Long-term memory and diagnostic logs are stored locally. The game uses room summaries for recall. Use local chat for private settings and memory management. In-game speech and chat bubbles can reach other people. Review your settings before recording or streaming.

## Troubleshooting

| Symptom | First check |
| --- | --- |
| English launcher missing | Download the [updated Beta 2 ZIP](https://github.com/LyraADHLS/VRChat-AI-Player/releases/tag/v0.1.0-beta.2) and extract it to a new folder. |
| Missing process audio helper | Use the Windows dual ZIP or complete the [source step](#run-the-current-source). |
| No captions or movement | Enable OSC and Chatbox on profile 0. Check that the AI client owns UDP 9000 and the app receives on 9001. |
| Captions work but nobody hears the AI | Check the selected voice, VAIO → B1, the AI microphone device and its mute state. [Audio checklist](docs/process-audio.md#who-can-hear-the-ai) |
| Echo or the AI hears itself | Check that only VAIO sends to B1. Disable all AUX sends. |
| You hear no other players | Check that the profile 1 monitor is running and plays to your headphones. For solo use, restore the Windows default output. |
| The avatar walks but cannot wave | Check the selected avatar profile and writable arm or gesture parameters. |

For development, start with [runtime.py](aiplayer/runtime.py) for scheduling. Under `aiplayer/`, `brain/` makes decisions, `motion/` runs them, `perception/` captures game input, `speech/` handles recognition and playback, and `memory/` stores and recalls text and images. See the [source guide](docs/continuous-presence.md#修改代码时从哪里看) for individual files.

Run `python tests/smoke.py` to check the offline path. For a list of options, run `python -m aiplayer --display-lang en --help`.

## License

The [VRC-AI Free Distribution License 1.0](LICENSE) permits use, modification and free distribution. Keep the copyright notice, project URL and full license with copies, and identify modified versions. Resale, paid downloads and paid bundles require prior written permission. Monetized videos and streams are allowed. You may charge separately for technical services if the same software version is freely available without the service. Earlier versions and third-party components retain their respective terms.
