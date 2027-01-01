# Self-driving rover

**[Drive it in your browser](https://dhchung86.github.io/self-driving-rover/)** (nothing to install)

Python driving code for a small 3D-printed rover, and a simulator to test it in.
The rover drives around a small town with its camera. A neural network finds its lane, cars,
people and cones. It gives way to people and oncoming cars, stops for stop signs, can be
driven by hand from a web page, and cuts its own motors when something goes wrong.

![The simulator: a small town seen from above, with the rover waiting for someone at a zebra crossing, and the neural network's labels on its camera picture](docs/simulator.png)

**Status: simulator only.** The driving code has not yet run on a real rover.

## Try it

You need Python 3.9 or newer from [python.org](https://www.python.org/downloads/). In a
terminal, in this folder:

```
python -m pip install numpy
python server.py
```

On a Mac, type `python3` in place of `python`. A page opens in your browser. Press
**Follow the road**, then try "Someone runs out", night, or crashing the program. Without numpy
it still runs, but uses the classic method in place of the neural network.

## How it works

| File | What it does |
|---|---|
| `rover/brain.py` | Decides where to go: hand driving, lane keeping, slowing for obstacles |
| `rover/net.py` | The neural network: labels each part of the picture as lane, car, person, cone or other |
| `rover/scene.py` | Turns those labels into where to steer and who to wait for, and remembers people who step out of view |
| `rover/vision.py` | The classic method: finds the lane (or a taped line) with hand-written rules, and tells if the floor is moving |
| `rover/signs.py` | Finds red patches, then a small neural network says which are stop signs |
| `rover/guard.py` | The last check before the motors. It can only reduce or cut the power |
| `rover/config.py` | Every number worth tuning |
| `rover/real.py` | The real camera, sensor and motors, on a Raspberry Pi 4 |
| `sim/world.py` | The virtual room, with uneven motors and noisy sensors |
| `sim/town.py` | The larger town: oncoming cars, people crossing, shadows, low sun and night |
| `train/train_scene.py` | Trains the scene network (needs numpy and PyTorch) and scores it in `train/SCENE_RESULTS.md` |
| `train/train_signs.py` | Trains the sign network (needs numpy) and scores it in `train/SIGN_RESULTS.md` |
| `sim/evaluate.py` | Scores the driving on the small tracks |
| `sim/evaluate_camera.py` | Compares a wide-angle camera with a standard one |
| `sim/evaluate_town.py` | Scores the driving in town, neural network against classic method |

The simulator and the rover run the same code in `rover/`. Only `real.py` is for the rover alone.

## The neural network

It is a small U-Net, a common design for labelling every part of a picture. Its training
pictures come from the simulator, which knows what each pixel really is, so nobody had to label
them by hand. It trains in the first town and is scored in a second one with different roads.

## Safety rules

The guard cuts motor power when:

- no command has arrived for 0.5 s (the program crashed or froze)
- the control page hasn't been heard for 0.5 s (the Wi-Fi dropped)
- it has tried to move for 2 s and the camera sees no movement (jammed)
- something is within 25 cm, or the distance sensor goes silent (forward only)
- someone presses Stop

The driving program also stops if the camera sees something standing in the lane, as the
distance sensor only looks straight ahead and notices things late round a bend.

On the rover, the guard is a separate process, so it outlives a crash of the main
program. Neither can help if the whole computer freezes. The switch on the motor
battery is the final stop.

## Results

[RESULTS_TOWN.md](RESULTS_TOWN.md) has the scores in town and [RESULTS.md](RESULTS.md) those on
the small tracks. Make your own with `python -m sim.evaluate_town` and `python -m sim.evaluate`, and
run the automated checks with `python -m unittest`.

## Known limits

- It is not bump-free. In busy simulated traffic, someone was bumped in 1 three-minute drive of 96.
- The simulated camera has no blur or lens distortion, and wide-angle lenses do distort.
- The scene network has only seen simulated pictures. It needs retraining on labelled photos from the
  real camera before it can be trusted on a real rover. Its people are simple toy figures.
- The classic method was tuned for the small road, not for the town, so the comparison favours the network.
- The second town has new roads, but the same style of cars, people, houses and light.
- The simulated floor is flat and hard. Real tires may slip or stall, above all on carpet.
- The jam check needs a floor with some texture. On a perfectly plain one it stops too early.
- It expects a dark road with lighter ground beside it, as on the simulated one.
- It must start in the right-hand lane, pointing along the road.
- It doesn't overtake. It waits for an obstacle to go.
- The sign network has only seen pictures made by the simulator, which are clean and simple.
  It must be retrained on photos from the real camera before it can be trusted on a real rover.
- It expects a wide-angle camera (102 degrees across). With a standard one,
  more people were bumped. [RESULTS_CAMERA.md](RESULTS_CAMERA.md) has the comparison. To use a standard one (66 degrees), set
  `LENS` to `"standard"` in `rover/config.py`. It then loses sight of people close by and to one side.
- The simulator only places signs where the camera can read them.
- It hasn't been tested on red signs that look very similar, such as "no entry".

## On the real rover

Install `requirements-rover.txt` on the Raspberry Pi, prop the rover up so all four wheels
hang free, and run `~/rover/bin/python -m rover.real` from this folder. It prints a web address
and a PIN. Check that Stop, a closed page and an unplugged sensor each stop the wheels
before it touches the floor. Never leave it switched on unattended.

## Credits

The code was written with an AI assistant (Claude).
