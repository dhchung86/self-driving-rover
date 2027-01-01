"""Every number you might want to tune, in one place."""

# --- Safety limits (used by rover/guard.py) ---------------------------------
COMMAND_TIMEOUT = 0.5    # seconds without a command before the motors stop
STUCK_TIME = 2.0         # seconds of trying to move, with no movement seen
MAX_THROTTLE = 0.70      # keeps the 3-6 V motors near 6 V on fresh AA cells
STOP_DISTANCE = 0.25     # metres: no driving forward closer than this
SENSOR_TIMEOUT = 0.5     # seconds without a distance reading = treat as blocked

# --- Driving (used by rover/brain.py) ----------------------------------------
LINK_TIMEOUT = 0.5       # seconds without hearing from the control page
SLOW_DISTANCE = 0.60     # metres: start slowing down for an obstacle here
MANUAL_SPEED = 0.55
MANUAL_TURN = 0.55
LINE_SPEED = 0.46        # throttle on a straight
LINE_CURVE_SPEED = 0.34  # throttle in a tight bend
STEER_P = 1.25           # steering strength: 1 = just what the bend needs
LOOK_AHEAD = 0.30        # 1 = steer by the far point only, 0 = the near point only
STEER_D = 0.01           # how much to react to a bend that is changing
TURN_EFFORT = 0.13       # extra power a turn needs, as four fixed wheels must skid
LINE_LOST_STOP = 1.2     # seconds without seeing the line before giving up
MIN_CONTRAST = 28        # how much darker than the floor the tape must be (0-255)
MOTION_THRESHOLD = 2.0   # average pixel change that counts as "we are moving"

# --- Road markings -------------------------------------------------------------
TRACK = "road"           # what to follow: "road" (two lanes) or "tape" (one dark line)
LANE_WIDTH = 0.30        # metres between the yellow centre line and the white edge
LINE_BRIGHTNESS = 25     # how much lighter than the road the paint must be (0-255)

# --- Traffic ---------------------------------------------------------------------
EYES = "network"         # "network" (rover/net.py, needs numpy) or "classic" (rover/vision.py)
PERSON_STOP = 0.85       # wait if a person is on the road, this far ahead (metres)
CAR_STOP = 0.52          # the same for a car or cone in our lane
REMEMBER = 6.0           # seconds to remember a person who has left the picture
TOP_SPEED = 0.62         # metres a second at full power, measured on the real rover
PATIENCE = 7.0           # after this long, go if the person is only standing by the road
CLOSE_WAIT = 2.5         # seconds to wait after something right in front has moved aside
WAIT_CLEAR = 1.0         # seconds the way must be clear before setting off again

# --- Stop signs -----------------------------------------------------------------
SIGN_SIZE = 0.075        # metres across
SIGN_STOP_AT = 0.50      # start stopping when the sign is about this far away
SIGN_WAIT = 2.0          # seconds to stand still
SIGN_SURE = 0.80         # how sure one look must be, 0 to 1
LOOK_W, LOOK_H = 96, 36  # the colour picture used for signs: the top half of the view

# --- Camera picture given to the brain ----------------------------------------
FRAME_W, FRAME_H = 64, 48   # small on purpose: fast, and enough to see tape
CAMERA_HEIGHT = 0.12        # metres above the floor
CAMERA_FORWARD = 0.09       # metres ahead of the rover's middle
CAMERA_TILT = 25            # degrees below level
CAMERA_WIDTH = 66           # degrees it sees, side to side
LENS = "wide"               # "wide" (102 degrees) or "standard" (66 degrees)
# A wide picture is the standard one with more at each side, at the same scale.
SEE_W = {"wide": 128, "standard": 64}       # the network's picture
LOOK_WIDE = {"wide": 192, "standard": 96}   # the picture used for signs
CAMERA_FLIPPED = False      # set True if the real picture is upside down
