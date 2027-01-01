# Wide-angle or standard camera?

Each drive is three minutes in busy traffic, in the simulator only. Make your own with
`python -m sim.evaluate_camera`.

| Version | Drives | Drives with a person bumped | Off to the side of the picture just before |
|---|---|---|---|
| Standard camera (66 degrees) | 96 | 6 | 6 |
| Wide-angle camera (102 degrees) | 96 | 2 | 0 |
| Wide-angle camera, with the longer wait below | 96 new ones | 1 | 1 |

No cars were bumped in any of them.

In both wide-angle bumps of the second row, someone crossed a few centimetres in front of the
bumper, where the camera can't see. The distance sensor saw them, but the rover set off as soon
as they left its narrow beam. It now waits 2.5 seconds (`CLOSE_WAIT` in `rover/config.py`). The
last row tests that on drives that weren't used to find the problem.

6 against 2 in 96 could still be chance. The cause is the better evidence for the wider camera.
One bump in 96 drives means the true rate could be as high as about 6 in 100.
