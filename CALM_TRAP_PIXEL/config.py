"""Central configuration for CALM TRAP: PIXEL EDITION."""

from pathlib import Path

# Project paths
APP_ROOT = Path(__file__).resolve().parent
ASSIGNMENT_ROOT = APP_ROOT.parent
LEVELS_DIR = APP_ROOT / "levels"
MODELS_DIR = APP_ROOT / "models"
SESSIONS_DIR = APP_ROOT / "data" / "sessions"

# Verified Part I CNN model & Haar cascade locations (ordered by priority)
PART1_MODEL_CANDIDATES = [
    MODELS_DIR / "stress_detector_cnn_exp4.h5",
    ASSIGNMENT_ROOT / "experiments" / "exp04_spatial_dropout_contrast" / "stress_detector_cnn_exp4.h5",
    ASSIGNMENT_ROOT / "Pack01b_DeploymentCode" / "emotion_stress_cnn.h5",
    ASSIGNMENT_ROOT / "experiments" / "exp06_slide_cnn_hyperparam_tuned" / "emotion_stress_cnn.h5",
]

PART1_CASCADE_CANDIDATES = [
    ASSIGNMENT_ROOT / "Pack01b_DeploymentCode" / "haarcascade_frontalface_default.xml",
]

# Part I CNN preprocessing contract (verified from Part I code)
CNN_INPUT_SIZE = (48, 48)
CNN_CLASS_LABELS = {0: "Calm", 1: "Stressed"}

# Display & logical pixel-art resolution (16:9 crisp nearest-neighbor scaling)
GAME_TITLE = "CALM TRAP: PIXEL EDITION"
INTERNAL_WIDTH = 480
INTERNAL_HEIGHT = 270
WINDOW_SCALE = 2  # 960x540 crisp 2x integer scale
WINDOW_WIDTH = INTERNAL_WIDTH * WINDOW_SCALE
WINDOW_HEIGHT = INTERNAL_HEIGHT * WINDOW_SCALE
TARGET_FPS = 60
TILE_SIZE = 16

# Player physics (in logical pixels / second)
PLAYER_WIDTH = 12
PLAYER_HEIGHT = 15
PLAYER_MOVE_SPEED = 128.0
PLAYER_ACCEL = 1150.0
PLAYER_DECEL = 1350.0
PLAYER_AIR_ACCEL = 850.0
GRAVITY = 720.0
MAX_FALL_SPEED = 320.0
JUMP_VELOCITY = -245.0
JUMP_CUT_MULTIPLIER = 0.55
COYOTE_TIME = 0.10       # seconds after leaving ground where jump still works
JUMP_BUFFER_TIME = 0.12  # seconds before landing where jump input is buffered

# Camera
CAMERA_SMOOTHING = 9.0

# Retro underground 16-bit palette (RGB)
COLOR_BG_DARK = (16, 17, 28)
COLOR_BG_WALL = (26, 28, 44)
COLOR_BG_BRICK = (34, 37, 58)
COLOR_STONE_TOP = (94, 108, 138)
COLOR_STONE_MID = (62, 72, 98)
COLOR_STONE_DARK = (39, 45, 64)
COLOR_STONE_HIGHLIGHT = (132, 149, 184)

COLOR_PLAYER_CAPE = (66, 206, 174)
COLOR_PLAYER_BODY = (232, 240, 250)
COLOR_PLAYER_VISOR = (28, 36, 56)
COLOR_PLAYER_OUTLINE = (14, 16, 26)

COLOR_HAZARD_RED = (235, 64, 78)
COLOR_HAZARD_GLOW = (255, 130, 110)
COLOR_PORTAL_OUTER = (74, 222, 128)
COLOR_PORTAL_INNER = (210, 255, 228)

COLOR_TEXT_WHITE = (242, 245, 252)
COLOR_TEXT_MUTED = (164, 176, 198)
COLOR_CALM = (72, 214, 122)
COLOR_ELEVATED = (245, 184, 58)
COLOR_CRITICAL = (240, 68, 78)

# Biofeedback stress tier boundaries (used from Phase 3 onward)
STRESS_CALM_MAX = 0.30
STRESS_CRITICAL_MIN = 0.70

# Gameplay lives, scoring & level progression (Phase 2)
INITIAL_LIVES = 5
SCORE_CHECKPOINT = 150
SCORE_LEVEL_CLEAR = 500
SCORE_DEATH_PENALTY = 50
LEVEL_FILES = ["level_01.json", "level_02.json", "level_03.json"]

# Trap & checkpoint pixel-art colors
COLOR_TRAP_METAL = (168, 178, 200)
COLOR_CRACKED_STONE = (112, 92, 84)
COLOR_CHECKPOINT_OFF = (100, 110, 132)
COLOR_CHECKPOINT_ON = (74, 222, 128)
COLOR_HEART = (235, 64, 88)
COLOR_DISAPPEAR_VEIN = (82, 210, 232)
