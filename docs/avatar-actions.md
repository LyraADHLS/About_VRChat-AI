# Avatar action state

## Ownership

The AI decides whether to change its expression, gesture, head direction, or
movement. The runtime does not infer social actions from player keywords,
nearby events, or vision descriptions. Events remain context that the AI may react
to in a later model turn.

The local action layer owns only execution details:

- smooth ramps instead of abrupt OSC jumps;
- holding a transient action for the requested duration;
- returning transient head and movement inputs to neutral;
- cancelling or replacing an older action in the same category;
- keeping movement and head look inputs in one state machine so separate tasks
  cannot reset each other.

In active mode the local controller varies weight shifts and gaze between
decisions. While the AI speaks, the playback level influences the free
upper body. Explicit pose holds retain control of their assigned joints.

The action interface is split into three levels:

```text
Macro: /input movement, running, turning
Meso: torso, head, gaze, posture, gestures
Micro: optional hand and arm actions supplied by the Avatar
```

## Control line

Head direction is another optional field in the AI's first control line:

```text
<<emotion=neutral gesture=nod head=right:normal>>
```

Supported directions:

```text
center
left
right
up
down
left-up
right-up
left-down
right-down
```

The optional value is the relative `power`: `soft / normal / strong` or a
number in `[0, 1]`. Power is clamped to `[0, safety.head_max_power]`.
The AI can specify a duration in milliseconds. The default head input lasts 700 ms.

- A new head request replaces the previous target and transitions smoothly.
- After the duration, the local state machine ramps back to neutral.
- `head=center` releases the input. The player retains the resulting orientation.
  Omitting `head` keeps the current plan.
- `soft`, `normal`, and `strong` specify input strength. With the desktop
  look input and fresh [AngularY](https://creators.vrchat.com/avatars/animator-parameters/)
  feedback, use `head=left:80deg` or `head=right:90deg` for a relative target
  of 1–360 degrees. The controller integrates yaw velocity, brakes before
  the target and reports an estimate. It stops on feedback loss or timeout.
  Set `[motion].angular_y_scale` to the measured degrees per second per unit
  of feedback, or zero to disable this mode. If you have independently measured
  a linear desktop input response, set `turn_deadzone` and `turn_max_dps` in
  that profile. This estimates rotation from the actual input and elapsed time.
  AngularY still checks for movement, direction and stopping. Setting
  `turn_max_dps = 0` restores velocity integration. Neither mode reads absolute heading.

## Palm targets

With [a measured arm profile](avatar-action-guide.md#相对转向和掌面定位),
`palms=0:2000` brings two relaxed palms together for two seconds and
`palms=8:1000` leaves an eight-centimetre gap. For one hand use
`palms=right:18:8:25:1800`. The three coordinates are right, up and forward
in centimetres relative to the chest. The final value is hold time in ms.
The solver drives the mapped shoulder, arm and finger channels. It leaves a
free arm available for other motion. Current and held targets are distinct
from measurements. A small estimated gap cannot confirm contact.

Use `palms=both:up:2000` for a straight overhead reach. Directions also
include `forward` and `side`. A mirrored point uses a nonnegative half-width.
For different goals, join the two hands and give one shared hold time,
as in `palms=left:up+right:shoulder:2:8:20:1500`. Both must be reachable.

With fingertip and head measurements, `palms=both:tips:crown:0:0:5:out:tipin-down:2000`
aims the fingertips inward and down at a point 5 cm in front of the crown,
with the elbows out. The neutral head landmarks (`crown`, `cheek`, `forehead`)
are chest-relative estimates. They do not track separate head turns.
Older calibrations remain usable for palm targets. Re-measure for missing
landmarks. If the Animator cannot reach overhead, adjust the arm, shoulder
and elbow ranges in Unity, re-measure, check contact poses, and update the
avatar in use. Changing only the Python code requires no avatar upload.

## Motion and dialogue

A direct movement request can start before the reply. For a recognisable
request, the runtime checks the requested sides and explicit order against
the proposed targets. A conflicting plan can be corrected once. Check
`actions[].steps`, `dispatched` and `blocked` in the latency log. A rejected
proposal is never an instruction to move. These checks cover a limited set
of phrases and joints. They cannot establish that a pose looks right.

A conversational gesture can wait for speech playback. An independent
body decision sees a pending reply as preparation. It can keep moving
while the speech model works. Explicit requests to speak after a movement
keep the audio on hold until the movement settles or its wait expires.

The standing controller continues to update its own destination while a
trajectory owns a joint. Starting locomotion during a return keeps that
destination separate from the moving joint. If a new stance leaves the
width of a swinging leg unspecified, the current swing finishes toward
its landing point. Subsequent steps from the old plan do not carry over.

## Dispatch states

Action execution distinguishes four states:

```text
requested   the model asked for an action
dispatched  the controller accepted the action for execution
blocked     the action was disabled, unsupported, or missing its parameter
confirmed   Avatar/bone feedback proved execution
```

The current runtime cannot produce general `confirmed` results. For relative
turns, compare `estimate_deg` and `integrated_angular_y_deg` in
`logs/turns.jsonl`. When comparable, `response_ratio` divides the integrated
feedback by the input estimate. `estimates_disagree` flags a difference
larger than both 2 degrees and 10% of the input estimate. Missing or
incomparable feedback leaves that check empty. Neither value measures
absolute heading, and the comparison never commands an extra turn.

A view input may rotate the
camera or the whole player. When both neck and torso are configured, the free
neck partially compensates for chest movement, especially while listening.
An explicit `neck` command takes priority and blends back into the standing
pose. This compensation leaves the camera and player orientation alone.

The body-state block also keeps the latest dispatched action values and the
latest blocking reason. This lets the AI repeat the last known command without
inventing values, while blocked movement is never reported as sent.

Ordinary dialogue can start with the reply. To request motion, add a control
line before the reply. Use `pose_path` for configured joints, whether the intent
changes one joint or coordinates several. The runtime also accepts the
individual fields described below. An explicit control line is required for
motion. A malformed control line can be retried before dispatch.

Optional body actions follow the same rule:

```text
torso=lean_in:normal
hand=left:point
arm=right:reach
```

These are emitted when the Avatar profile declares the corresponding mapping.
The legacy hand and arm pose fields use integer presets. Continuous arm axes
and the optional body axes can interpolate between successive pose targets.

```text
<<silence left_arm=600:0.6:0.4:0:0.2/hold left_fingers=500:0.8:0/hold neck=left:soft:1000>>
<<silence left_fingers=release>>
```

The second line releases the fingers while the arm holds its target.
Shoulders and fingers use the same path, hold, and release syntax.
Each group only sends the values of its own mapped Avatar parameters.

With seven signed axes per hand the controller accepts five independent curls
(thumb to little finger), thumb opposition and finger spread. For example,
`left_fingers=580:0.57:-1:-1:1:1:0.71:1/hold:1000` extends the index and
middle fingers. In a direct finger command the two-value form still means
grip and index. Within `pose_path`, a partial list always follows the active
profile's axis order.

After [measuring the fingers](avatar-action-guide.md#独立控制五指),
`right_fingers=580:pinch:index:0:-1` requests a zero-centimetre thumb-to-index
pad gap with the other three fingers extended. Omit the last value to keep
their current curl. With an arm calibration, use `thumb`, `index`, `middle`,
`ring` or `little` in place of `tips` to position that fingertip. Give the hand
one shape and let `palms` control the hold. A separate timeline would move
the chosen tip during positioning. Echoed control values give an estimate
of fingertip position. They cannot confirm physical contact.

A coordinated pose uses one timeline for all mapped joint groups, including
arms, shoulders, fingers, neck, torso, waist, pelvis, and legs. Each stage
starts with a duration. Use `+` for simultaneous targets and `/` for the next
stage. For example, raise the arm, look toward it while rolling the wrist, and
then return to rest:

```text
<<silence pose_path=650:left_arm:0.55:0.4:0:0.2/750:neck:-0.3:-0.25+left_arm:keep:keep:0.25>>
```

This uses the same calibrated axes as the avatar's standalone controls. Leave
out trailing axes to preserve their targets. Use `keep` to skip an axis before
one you want to change. The timeline starts from the current pose and leaves
groups outside it untouched.
Each movement stage can take 100–6000 ms. One timeline supports up to eight
movement stages and up to four holds. A stage that changes only the torso
keeps the previous leg and pelvis targets, so it can lean forward from a squat.
Use `hold:1200` between movements for a pause of 100–30000 ms. End with
`/hold:5000` to hold for five seconds and then return to rest (100–30000 ms),
or `/hold` to keep the final pose across conversation. A new target replaces the
affected group from its present pose.
`idle=still` releases all groups and cancels their remaining stages.

Configured waist, pelvis and leg channels can join the same timeline. For
example, shift the pelvis left, then bend and swing the right leg forward:

```text
<<silence pose_path=500:pelvis:-0.35:0:0.1/650:right_leg:0.25:0.45:0.1/hold:900>>
```

The leg inputs specify joint poses. Confirm the support foot and balance in
the game. Starting a walk releases the pelvis and leg targets.

Movement remains independently gated by `safety.allow_move`.

`balance=-0.2:0.5` sets a persistent standing balance goal. The first value
is the preferred side from -1 (left) to 1 (right). The second sets the amount
of weight shifting from 0 to 1. The local controller composes shoulder,
waist, pelvis, and leg control using the groups already mapped by the profile.
Specific joint paths take priority. `balance=off` releases the balance goal.

## VRChat outputs

Every smoothing tick sends one coherent VRChat input update:

```text
/input/Vertical
/input/Horizontal
/input/LookHorizontal
/input/LookVertical
/input/Run
```

On desktop, horizontal look turns the player and vertical look changes camera pitch.
The desktop profile also enables independent eye input with `gaze = true` under
`[capabilities]`. Set it to false when another application owns eye tracking.
For a glance, `<<silence gaze=right:soft:500>>` sends pitch and yaw to
`/tracking/eye/CenterPitchYaw`, then sends a centered direction at the end.
Positive pitch points down and positive yaw points right. VRChat resumes automatic
eye look after ten seconds without eye input. Visibility depends on the avatar
and the player's eye tracking settings. [VRChat eye tracking](https://docs.vrchat.com/docs/osc-eye-tracking)

The player starts in `idle=active`. Between turns, the local controller makes
small glances with variable pauses and returns the eyes to center. The AI's
listening focus narrows the glances and lengthens the pauses. Each explicit
gaze command (including a centered hold or a gaze step in a path) takes
priority for its duration. Use `idle=free` for explicit movements only and
`idle=still` to stand still. These glances use no screenshots or model calls.

A mixed plan can sequence a glance and a turn, for example
`<<silence motion_path=gaze:right:soft:500/head:right:normal:600>>`.
In active mode, adding `activity` to a mixed plan lets the AI consider continuing
the activity up to twice. A timely response appends steps. Without a response
the current plan finishes and releases its inputs.

When someone speaks during an open continuation offer, the AI receives the current
step and its remaining time with the conversation. It can reply and append
steps in the same turn using `action=continue` with the offered path field.
A late append expires while the spoken reply can still go through. Omitting
movement lets the plan finish. A fresh movement command can replace it, and
`idle=still` cancels the remaining steps.

For a custom head or gaze animation, define float parameters in the avatar
Animator and map them in an Avatar profile:

```toml
[parameters]
head_horizontal = "HeadTurnX"
head_vertical = "HeadTurnY"

[motion]
tick_ms = 50
ramp_ms = 120
```

`config.toml` selects the profile:

```toml
[avatar]
profile_file = "avatar_profiles/default.toml"
```

See `avatar_profiles/README.md` for a copyable profile template and setup
instructions.

The same normalized values are then also sent to:

```text
/avatar/parameters/HeadTurnX
/avatar/parameters/HeadTurnY
```

Leave the two parameter names empty if the avatar does not define them.

## Safety and limits

```toml
[safety]
head_max_power = 0.8
head_max_ms = 3000
```

`head_max_ms` limits a single continuous turn. A later turn may request another
turn, but the runtime does not loop the LLM just to keep an action alive.

The action state is local and continuous across STT utterance boundaries.
Emotion and thinking remain persistent until the AI changes them. Gesture, head,
and movement are transient.

The runtime also injects a compact body-state block into each turn. It reports
the last executed instruction, remaining transient duration, persisted emotion,
and whether the Avatar changed. These values are explicitly marked as
unconfirmed until an Avatar feedback channel is implemented. The AI must not claim
that an action succeeded only because OSC was sent.

Normal shutdown resets transient channels, emotion, and thinking to safe
defaults. Avatar changes discard the previous Avatar's recorded physical state
without reusing stale parameter names for the new Avatar.

## Current boundary

The controller estimates palm and elbow positions from a calibrated rig.
Avatar IK, clothing, tracking overrides and network interpolation can change
the visible result. Independent finger control is limited to the axes exposed
by the active profile.

This version supports relative directions. It does not yet convert a visible
person's image position into a bearing, track that person across frames, or
link the person to a speaker identity. Those belong to the later
vision/voice/person-association work, not to this local execution layer.

A screenshot also does not provide a reliable world-space target. Until camera
pose, visual tracks, navigation state, and collision checks are available,
movement remains a bounded input pulse rather than autonomous walking. Do not
exercise it as an approach/navigation system.
