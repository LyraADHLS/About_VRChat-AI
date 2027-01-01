# Process audio capture

The default configuration separates two VRChat clients by process ID.

- The AI client (`profile=0`) supplies the game audio for speech recognition.
- The player client (`profile=1`) supplies the game audio that `audio_monitor`
  forwards to the player's headphones.
- Voicemeeter routes synthesized speech from `Voicemeeter Input` to B1,
  which serves as the AI client's microphone.

When monitoring is active, route both game clients to `Voicemeeter AUX Input`
and disable the AUX outputs to avoid duplicate playback and feedback.
When returning to a single client without the monitor, restore the VRChat
output device in Windows Volume Mixer to the default playback device.

## Routing

Use VRC Quick Launcher with AI on `--profile=0`, or start both desktop clients
sequentially with the repository launcher:

```bat
VRChat.bat --dual "C:\path\to\launch.exe"
```

Close existing VRChat clients before using `--dual`. VRChat saves a shared
desktop microphone preference. The launcher sets and checks B1 for the AI
client before opening the player client with the physical microphone. The game
logs confirm the selected input for each profile. Both profiles use distinct
OSC ports. Existing clients can still be opened manually with their microphone
chosen in game.

For manual dual launch, give the AI client the OSC ports configured in
`[osc]`. With the default ports, use `--osc=9000:127.0.0.1:9001` for the AI
client and `--osc=9002:127.0.0.1:9003` for the player client. The application
checks for an occupied local OSC port before starting in process-audio mode.

```text
VRChat app playback -> Voicemeeter AUX Input (silent)
Player process (`profile=1`) -> process-loopback monitor -> headphones
Player microphone -> physical microphone

AI process (`profile=0`) -> process-loopback capture -> STT
AI microphone    <- Voicemeeter Out B1
TTS output        -> Voicemeeter Input
```

In the Windows volume mixer, point VRChat playback at the silent AUX input and
leave the system output on the headphones. Both clients can share AUX because
the native loopback helper captures the selected process. If AUX is also the
system default, the monitor uses the one available physical playback device.
With multiple physical devices, set `audio_monitor.device` to the desired one.

The process helper captures each client separately: AI for STT, and the player
for physical playback. VoiceMeeter routes only TTS to virtual output B1. The AI
VRChat client renders world audio to `Voicemeeter AUX Input`, where it is
captured by process loopback without being routed back to a hardware output.
The AI-controlled microphone uses `Voicemeeter Out B1`.

## Automatic selection

The default configuration is:

```toml
[stt]
capture_mode = "process"
process_profile = "0"
process_name = "VRChat.exe"
process_sample_rate = 16000
process_helper = "tools/ProcessAudioCapture/publish/process-audio-capture.exe"

[audio_monitor]
enabled = true
process_profile = "1"
device = ""
```

Use a single playback path to the physical headphones to avoid hearing the game
twice. `device = ""` follows the current Windows default output, so
switching between speakers and a headset does not require editing the config.
If the default is virtual, the monitor can use a single available physical
device. If more than one is available, select the intended physical device in
the configuration.

STT prefers the newest matching `--profile=0` process. A single client
with a readable command line and no profile argument is also eligible.
The helper captures the selected process tree. If selection or capture fails,
the default `process` mode waits for the selected game and reconnects automatically.
Completed utterances stay queued for transcription during a reconnect.

The helper accepts an optional `--sample-rate` argument and defaults to
44100 Hz for direct playback diagnostics. AI STT requests 16000 Hz so
SenseVoice receives its native input format directly. The player playback monitor
leaves the rate at 44100 Hz to preserve physical playback quality.

With the default 16 kHz stereo process capture and Silero voice detection, an idle
avatar with neck and torso controls can turn slightly toward a speaker. The first
320 ms of speech provide a single left or right cue. Unclear audio leaves the pose
alone. Explicit actions take priority, and the cue never moves the camera or player.

Choose `auto` to permit fallback to the whole playback device, or
`speaker` to listen to that device directly.

## Building the helper

The build environment requires the .NET 10 SDK:

```powershell
powershell -ExecutionPolicy Bypass -File tools/build_process_audio.ps1
```

The output is a self-contained single executable:

```text
tools/ProcessAudioCapture/publish/process-audio-capture.exe
```

The release ZIP includes the executable. Users of the ZIP do not need the
.NET SDK or a C# compiler. When upgrading a source checkout from helper 1.0,
run the build command once. Helper 1.1 watches the AI process passed via
`--parent-pid` and exits when its window closes, even if VRChat stays open.

## Diagnostics

Verify native capture:

```powershell
python tools/process_audio_probe.py --seconds 4
```

Verify the full native-capture to SenseVoice path:

```powershell
python tools/process_stt_probe.py --seconds 25
```

The normal runtime log should contain:

```text
[stt] 正在监听进程：VRChat.exe pid=... format=...
```

An explicit fallback message indicates that process capture was not available.

### Who can hear the AI?

The default dual setup samples [VRChat's microphone parameters](https://creators.vrchat.com/avatars/animator-parameters/)
during local playback using the existing OSCQuery connection. In
`logs/playback.jsonl`, match `session` and `turn` to the reply. Check
`muted_samples` and `unmuted_samples` first. Two zero counts mean no mute
reading. `voice_peak` is the highest sampled input level. A null peak means
there were no valid readings. Short sounds may fall between samples.

A local reading cannot tell you what another player heard. Test with the AI,
the player client and one other player in the same instance, standing together.

1. Watch the VAIO and B1 meters in Banana when the AI speaks. With this preset
   only VAIO feeds B1. Turn off direct monitoring of VAIO through A1 for this
   test. Hearing the synthesizer directly can hide a broken microphone path.
2. On the AI client, check the selected B1 microphone, its input meter and
   the in-game mute indicator. Keep the player client on its physical mic.
3. Confirm that the player client's audio reaches your headphones through
   `[audio-monitor]`. If that player hears the AI in game, compare with the
   other player's voice volume, individual mute and distance. Try the same
   positions in another world if the result depends on the room.
4. Compare the two players' observations with the local time and `session`
   in `logs/latency.jsonl`. `tts_playing` covers only the local output.
   Neither the monitor nor an OSC caption confirms remote voice delivery.

### UDP 9000 conflict on Windows

If another application binds UDP 9000 before VRChat starts, VRChat may log
`Could not Start OSC: Address already in use`. With the default settings, this
prevents the AI client from receiving movement and caption commands. Console
replies and speech synthesis can still work. GPT-SoVITS uses TCP 9880 by default,
and Voicemeeter routes the audio to the game microphone.

At startup a missing, ambiguous or non-VRChat receiver produces a warning
when the local port is checked. A confirmed mismatch between VRChat profiles
stops startup to avoid moving the wrong player.

Run the following command to check which process owns UDP 9000.

```powershell
Get-NetUDPEndpoint -LocalPort 9000 | ForEach-Object {
    Get-Process -Id $_.OwningProcess | Select-Object Id, ProcessName
}
```

If another application owns the port, release it and restart the AI client.
Verify that VRChat now owns UDP 9000 and send a test caption.
For SDK body testing, reselect the SDK test avatar if the restart loads the
uploaded avatar. Check that the game itself owns the port. The AI program listens for
OSC feedback on UDP 9001 by default.
