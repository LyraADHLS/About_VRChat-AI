"""Check whole-body timing with no player, clock, OSC socket or avatar files."""

import unittest

from aiplayer.config import Avatar, Safety
from aiplayer.motion.plan import PoseKeyframe, PoseStage
from aiplayer.motion.trajectory import PoseSample, PoseTimeline, ScheduledPath, sample_pose_frame


class PosePlanning(unittest.TestCase):
    def setUp(self):
        self.avatar = Avatar(foot_lift_param="Lift", body_axes={
            "pelvis": ("Side", "Forward", "Drop"), "waist": ("Bend",),
            "left_leg": ("HipL", "KneeL", "AnkleL", "WidthL"),
            "right_leg": ("HipR", "KneeR", "AnkleR", "WidthR"),
        })

    def test_standing_takes_over_on_the_return_boundary_and_keeps_the_landing_width(self):
        raised = (.3, .5, .2, .4)
        path = ScheduledPath(100., (0.,) * 4, (
            PoseKeyframe(600, raised),
            PoseKeyframe(400, (0., 0., 0., .4), settle_into_standing=True),
        ))
        rest = (.04, .08, .12, .1)
        self.assertFalse(path.sample(100.599999, "left_leg", rest, Safety()).moving_target)
        at_join = path.sample(100.6, "left_leg", rest, Safety())
        self.assertEqual(at_join.pose, raised)
        self.assertTrue(at_join.moving_target)
        end = path.sample(101., "left_leg", rest, Safety())
        self.assertTrue(end.finished)
        self.assertEqual(end.pose, (.04, .08, .12, .4))

    def test_both_feet_land_on_the_upper_body_clock(self):
        rest = {ch: (0.,) * len(axes) for ch, axes in self.avatar.body_axes.items()}
        rest["foot_lift"] = (0.,)
        sample = PoseSample(self.avatar, Safety(), rest.copy())
        stage = PoseStage(600, {"waist": (.38,), "left_leg": (0., 0., 0., .4), "right_leg": (0., 0., 0., .4)})
        timeline = PoseTimeline(sample, (stage,))
        lift = [frame.pose[0] for frame in timeline.paths["foot_lift"].frames]
        self.assertLess(min(lift), 0)
        self.assertGreater(max(lift), 0)
        self.assertEqual(timeline.paths["waist"].frames[0].duration_ms, round(timeline.authored_duration * 1000))
        for channel, path in timeline.paths.items():
            self.assertEqual(sum(f.duration_ms for f in path.frames), round(timeline.release_duration * 1000))
            self.assertEqual(path.frames[-1].pose, rest[channel])
        self.assertEqual(sample.positions, rest)
        self.assertEqual(PoseTimeline(sample, (stage,)).paths, timeline.paths)

    def test_reversal_brakes_without_stopping_the_other_joints_early(self):
        sample = PoseSample(Avatar(), Safety(), {"waist": (.2,), "right": (.1, .1, 0.)},
                            incoming={"waist": (6., (.0005,))})
        stage = PoseStage(120, {"waist": (.1,), "right_arm": (.14, .1, .1)})
        timeline = PoseTimeline(sample, (stage,))
        waist = timeline.paths["waist"]
        self.assertAlmostEqual(waist.start[0], .203)
        frame = waist.frames[0]
        self.assertEqual(frame.start_velocity, (.0005,))
        self.assertGreater(frame.duration_ms, stage.duration_ms)
        self.assertEqual(timeline.paths["right_arm"].frames[0].duration_ms, frame.duration_ms)
        pose, speed = sample_pose_frame(waist.start, frame.pose, frame.start_velocity, frame.end_velocity,
                                        1, frame.duration_ms)
        self.assertGreater(pose[0], waist.start[0])
        self.assertGreater(speed[0], 0)

    def test_rising_keeps_foot_width_and_can_lend_its_duration_to_the_waist(self):
        positions = {"pelvis": (.8, 0., .7), "waist": (.1,),
                     "left_leg": (.15, .4, .1, .3), "right_leg": (.15, .4, .1, .4)}
        sample = PoseSample(self.avatar, Safety(), positions)
        active = set(positions)
        paths = sample.release_paths(active, 200, plant_feet=True, follow_support={"waist"})
        rise = paths["pelvis"].frames[-1].duration_ms
        self.assertGreater(rise, 200)
        self.assertEqual(paths["waist"].frames[-1].duration_ms, rise)
        for leg in ("left_leg", "right_leg"):
            self.assertEqual(paths[leg].frames[-1].pose, (0., 0., 0., positions[leg][3]))
            self.assertEqual(paths[leg].frames[-1].duration_ms, rise)
        self.assertEqual(active, set(positions))

    def test_automatic_return_is_not_part_of_the_authored_command(self):
        sample = PoseSample(self.avatar, Safety(torso_max_power=.45), {"waist": (0.,)},
                            balance=frozenset({"waist"}))
        command, path = sample.joint_path("waist", (PoseKeyframe(500, (.9,)),), return_to_neutral=True)
        self.assertEqual(command, (PoseKeyframe(500, (.45,)),))
        self.assertEqual(len(path.frames), 2)
        self.assertTrue(path.frames[-1].settle_into_standing)
