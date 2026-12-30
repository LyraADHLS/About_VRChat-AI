"""The model-facing scene must not include noisy room telemetry."""

from __future__ import annotations

import unittest

from aiplayer.runtime import WorldState


class WorldContextTests(unittest.TestCase):
    def test_players_and_recent_events_are_not_rendered(self) -> None:
        world = WorldState()
        world.world = "wrld_test"
        world.world_name = "测试世界"
        world.add_player("Kai")
        world.add_player("Mio")
        world.note("Kai 进来了")
        world.note("换了头像")

        rendered = world.render()

        self.assertEqual(rendered, "所在世界：测试世界")
        self.assertNotIn("Kai", rendered)
        self.assertNotIn("Mio", rendered)
        self.assertNotIn("刚刚发生", rendered)


if __name__ == "__main__":
    unittest.main()
