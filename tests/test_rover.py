"""Checks for the safety rules and the driving.   Run:  python -m unittest"""
import json
import unittest

from rover import config as cfg
from rover.brain import Brain
from rover.guard import MotorGuard
from rover.vision import find_lane, find_line, picture_change
from sim.evaluate import begin, fault, lap, obstacle, run, sign
from sim.evaluate_town import runs_out, traffic
from sim.session import SimSession

try:
    import numpy
except ImportError:
    numpy = None


def ready_guard(distance=2.0):
    g = MotorGuard(0.0)
    g.saw_distance(distance, 0.0)
    return g


class GuardRules(unittest.TestCase):
    def test_nothing_moves_before_the_first_command(self):
        self.assertEqual(ready_guard().output(0.0), (0.0, 0.0))

    def test_stops_when_commands_stop(self):
        g = ready_guard()
        g.command(0.5, 0.5, 0.0)
        self.assertEqual(g.output(0.1), (0.5, 0.5))
        g.saw_distance(2.0, 0.6)
        self.assertEqual(g.output(0.6), (0.0, 0.0))

    def test_power_is_capped(self):
        g = ready_guard()
        g.command(9, -9, 0.0)
        self.assertEqual(g.output(0.0), (cfg.MAX_THROTTLE, -cfg.MAX_THROTTLE))

    def test_close_obstacle_blocks_forward_but_not_reverse_or_turning(self):
        g = ready_guard(0.10)
        g.command(0.5, 0.5, 0.0)
        self.assertEqual(g.output(0.0), (0.0, 0.0))
        g.command(-0.5, -0.5, 0.0)
        self.assertEqual(g.output(0.0), (-0.5, -0.5))
        g.command(0.4, -0.4, 0.0)
        self.assertEqual(g.output(0.0), (0.4, -0.4))

    def test_silent_distance_sensor_blocks_forward(self):
        g = ready_guard()
        g.command(0.5, 0.5, 0.9)
        self.assertEqual(g.output(0.9), (0.0, 0.0))

    def test_stuck_wheels_stop_and_stay_stopped(self):
        g = ready_guard()
        for i in range(40):
            t = i * 0.1
            g.saw_distance(2.0, t)
            g.command(0.5, 0.5, t)
            power = g.output(t)
        self.assertEqual((power, g.latched), ((0.0, 0.0), "stuck"))
        g.reset(4.0)
        g.command(0.5, 0.5, 4.0)
        g.saw_distance(2.0, 4.0)
        self.assertEqual(g.output(4.0), (0.5, 0.5))

    def test_emergency_stop_needs_a_reset(self):
        g = ready_guard()
        g.emergency_stop()
        g.command(0.5, 0.5, 0.0)
        self.assertEqual(g.output(0.0), (0.0, 0.0))


class Vision(unittest.TestCase):
    def picture(self, column=None):
        rows = [bytearray([205] * cfg.FRAME_W) for _ in range(cfg.FRAME_H)]
        if column is not None:
            for r in rows:
                r[column:column + 4] = bytes([45] * 4)
        return b"".join(rows)

    def test_finds_tape_on_the_correct_side(self):
        self.assertLess(find_line(self.picture(8))[0], -0.5)
        self.assertGreater(find_line(self.picture(50))[0], 0.5)

    def test_tells_the_road_markings_apart(self):
        def road(left, right, line):                       # grass edges and a yellow line
            row = bytearray([70] * cfg.FRAME_W)
            row[:left], row[right:] = bytes([120] * left), bytes([120] * (cfg.FRAME_W - right))
            row[line:line + 2] = bytes([180] * 2)
            return bytes(row) * cfg.FRAME_H
        self.assertIsNotNone(find_lane(road(0, 50, 14))[1])
        self.assertEqual(find_lane(bytes([70] * cfg.FRAME_W * cfg.FRAME_H)), (None, None))

    def test_sees_nothing_on_a_bare_floor(self):
        self.assertEqual(find_line(self.picture()), (None, None))

    def test_a_flickering_lamp_is_not_movement(self):
        dim = self.picture(30)
        bright = bytes(p + 20 for p in dim)
        self.assertLess(picture_change(dim, bright), cfg.MOTION_THRESHOLD)


class Driving(unittest.TestCase):
    def test_finishes_laps(self):
        for seed in range(4):
            for track in ("road", "worn", "fresh", "faded", "gap"):
                done, _, furthest = lap(seed, track)
                self.assertTrue(done and furthest < 0.10, "%s, seed %d" % (track, seed))

    def test_stops_for_an_obstacle_then_carries_on(self):
        for seed in range(4):
            stopped, gap, carried_on = obstacle(seed)
            self.assertTrue(stopped and carried_on and gap > 0.15, "seed %d" % seed)

    def test_stops_for_stop_signs_only(self):
        for seed in range(3):
            stood, gap, _ = sign(seed, "stop")
            self.assertTrue(stood and gap > 15, "seed %d" % seed)
            for kind in ("ball", "box", "yield"):
                self.assertEqual(sign(seed, kind)[2], 0, kind)

    def test_one_button_gets_it_going_again(self):
        for trouble in ({"fault": "crash"}, {"fault": "jam"}, {"fault": "wifi"}, {"stop": True}):
            s, _ = begin(2)
            run(s, 2)
            s.request(trouble)
            run(s, 4)
            self.assertEqual(s.power, (0.0, 0.0), trouble)
            s.request({"go": True})
            before = s.world.trail
            run(s, 2)
            self.assertGreater(s.world.trail, before + 0.2, trouble)

    def test_faults_cut_the_power_in_time(self):
        for seed in range(4):
            self.assertLessEqual(fault(seed, "wifi"), 0.6)
            self.assertLessEqual(fault(seed, "crash"), 0.6)
            self.assertLessEqual(fault(seed, "jam"), 2.6)

    def test_lost_wifi_does_not_restart_by_itself(self):
        s, _ = begin(1)
        run(s, 1)
        s.request({"fault": "wifi"})
        run(s, 1)
        s.request({"fault": "wifi"})
        run(s, 1)
        self.assertEqual((s.brain.mode, s.power), (Brain.IDLE, (0.0, 0.0)))

    def test_hand_driving_goes_the_right_way(self):
        s = SimSession(1)
        s.request({"mode": "manual"})
        before = s.world.heading
        for _ in range(8):
            s.request({"drive": [0, 1]})
            s.advance(0.1)
        self.assertGreater(s.world.heading, before)      # map's y points down: right

    def test_page_messages(self):
        state = json.loads(SimSession(1).handle('{"first": true, "dt": 0.1}'))
        self.assertIn("map", state)


@unittest.skipIf(numpy is None, "the neural network needs numpy")
class Town(unittest.TestCase):
    def test_gives_way_in_traffic(self):
        for seed, light in ((1, "clear"), (2, "night")):
            _, people, cars, laps, gave_up = traffic((seed, light, "network"))
            self.assertEqual((people, cars, gave_up), (0, 0, False), light)
            self.assertGreaterEqual(laps, 1, light)

    def test_stops_for_someone_who_runs_out(self):
        for seed in range(4):
            self.assertFalse(runs_out((seed, 1.0, "network"))[2], "seed %d" % seed)

    def test_lets_people_right_in_front_get_clear(self):
        for seed, light in ((57, "shadows"), (66, "glare")):      # it once bumped someone here
            self.assertEqual(traffic((seed, light, "network"))[1], 0, "seed %d" % seed)

    def test_both_cameras_and_both_ways_of_seeing_run(self):
        for lens in ("wide", "standard"):
            for eyes in ("network", "classic"):
                s = SimSession(1)
                s.handle(json.dumps({"restart": {"track": "town", "lens": lens, "eyes": eyes}}))
                state = json.loads(s.handle('{"mode": "line", "dt": 1.0}'))
                self.assertEqual((state["eyes"], "labels" in state), (eyes, eyes == "network"))


if __name__ == "__main__":
    unittest.main()
