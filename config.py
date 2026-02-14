"""Configuration constants for AnalFace."""

import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Face landmarker model
FACE_LANDMARKER_MODEL = os.path.join(MODELS_DIR, "face_landmarker.task")

# Gender model files
GENDER_PROTO = os.path.join(MODELS_DIR, "gender_deploy.prototxt")
GENDER_MODEL = os.path.join(MODELS_DIR, "gender_net.caffemodel")

# ML beauty model
BEAUTY_MODEL = os.path.join(MODELS_DIR, "resnet18_beauty.pth")

# --- Model URLs ---
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)
GENDER_PROTO_URL = (
    "https://raw.githubusercontent.com/spmallick/learnopencv/master/"
    "AgeGender/gender_deploy.prototxt"
)
GENDER_MODEL_URL = (
    "https://github.com/GilLevi/AgeGenderDeepLearning/raw/"
    "refs/heads/master/models/gender_net.caffemodel"
)

# --- Gender Classification ---
GENDER_LABELS = ["Male", "Female"]
GENDER_VOTE_WINDOW = 15  # Rolling vote frames for stability
GENDER_INPUT_SIZE = (227, 227)
GENDER_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

# --- MediaPipe Face Mesh ---
FACE_MESH_MAX_FACES = 1
FACE_MESH_MIN_DETECTION_CONFIDENCE = 0.5
FACE_MESH_MIN_TRACKING_CONFIDENCE = 0.5

# Key landmark indices (MediaPipe 468-point face mesh)
# Reference: https://github.com/google/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png
LANDMARKS = {
    # Eyes
    "left_eye_inner": 133,
    "left_eye_outer": 33,
    "left_eye_top": 159,
    "left_eye_bottom": 145,
    "right_eye_inner": 362,
    "right_eye_outer": 263,
    "right_eye_top": 386,
    "right_eye_bottom": 374,
    # Eyebrows
    "left_brow_inner": 107,
    "left_brow_outer": 70,
    "left_brow_top": 105,
    "right_brow_inner": 336,
    "right_brow_outer": 300,
    "right_brow_top": 334,
    # Nose
    "nose_tip": 1,
    "nose_bridge": 6,
    "nose_left": 129,
    "nose_right": 358,
    "nose_bottom": 2,
    # Mouth
    "mouth_left": 61,
    "mouth_right": 291,
    "upper_lip_top": 13,
    "lower_lip_bottom": 14,
    "upper_lip_bottom": 0,
    "lower_lip_top": 17,
    # Face outline
    "chin": 152,
    "forehead_top": 10,
    "left_cheek": 234,
    "right_cheek": 454,
    "left_temple": 127,
    "right_temple": 356,
    "left_jaw": 172,
    "right_jaw": 397,
    "left_cheekbone": 116,
    "right_cheekbone": 345,
}

# Symmetry pairs: (left_landmark, right_landmark)
SYMMETRY_PAIRS = [
    ("left_eye_inner", "right_eye_inner"),
    ("left_eye_outer", "right_eye_outer"),
    ("left_eye_top", "right_eye_top"),
    ("left_eye_bottom", "right_eye_bottom"),
    ("left_brow_inner", "right_brow_inner"),
    ("left_brow_outer", "right_brow_outer"),
    ("left_brow_top", "right_brow_top"),
    ("nose_left", "nose_right"),
    ("mouth_left", "mouth_right"),
    ("left_cheek", "right_cheek"),
    ("left_temple", "right_temple"),
    ("left_jaw", "right_jaw"),
    ("left_cheekbone", "right_cheekbone"),
]

# Weights for symmetry pairs (eyes and mouth weighted higher)
SYMMETRY_WEIGHTS = {
    ("left_eye_inner", "right_eye_inner"): 1.5,
    ("left_eye_outer", "right_eye_outer"): 1.5,
    ("left_eye_top", "right_eye_top"): 1.2,
    ("left_eye_bottom", "right_eye_bottom"): 1.2,
    ("left_brow_inner", "right_brow_inner"): 1.0,
    ("left_brow_outer", "right_brow_outer"): 1.0,
    ("left_brow_top", "right_brow_top"): 0.8,
    ("nose_left", "nose_right"): 1.0,
    ("mouth_left", "mouth_right"): 1.5,
    ("left_cheek", "right_cheek"): 0.8,
    ("left_temple", "right_temple"): 0.6,
    ("left_jaw", "right_jaw"): 1.0,
    ("left_cheekbone", "right_cheekbone"): 1.0,
}

# --- Proportions: Gender-Specific Ideal Ratios ---
# Format: (ratio_name, female_ideal, male_ideal, tolerance)
PROPORTION_IDEALS = {
    "face_width_to_height": {
        "Female": (0.62, 0.08),  # (ideal, tolerance) - narrower oval
        "Male": (0.70, 0.08),    # squarer face
    },
    "jaw_to_cheekbone": {
        "Female": (0.75, 0.10),  # softer jaw
        "Male": (0.88, 0.10),    # stronger jaw
    },
    "eye_width_to_face": {
        "Female": (0.23, 0.04),
        "Male": (0.22, 0.04),
    },
    "inter_eye_to_eye_width": {
        "Female": (1.0, 0.15),   # ideally one eye-width apart
        "Male": (1.0, 0.15),
    },
    "nose_width_to_inter_eye": {
        "Female": (0.70, 0.10),  # smaller nose
        "Male": (0.80, 0.10),    # slightly larger nose
    },
    "lip_ratio": {
        "Female": (0.65, 0.12),  # fuller lower lip
        "Male": (0.55, 0.12),    # more balanced
    },
    "upper_third": {
        "Female": (0.33, 0.05),  # facial thirds
        "Male": (0.33, 0.05),
    },
    "middle_third": {
        "Female": (0.33, 0.05),
        "Male": (0.33, 0.05),
    },
    "lower_third": {
        "Female": (0.33, 0.05),
        "Male": (0.33, 0.05),
    },
    "mouth_to_face_width": {
        "Female": (0.38, 0.06),
        "Male": (0.36, 0.06),
    },
}

# --- Rating Engine ---
# Weights: (symmetry, proportions, ml_beauty) per gender
RATING_WEIGHTS = {
    "Female": (0.30, 0.30, 0.40),
    "Male": (0.35, 0.35, 0.30),
}

# Fallback weights when ML model is unavailable
RATING_WEIGHTS_NO_ML = {
    "Female": (0.50, 0.50, 0.0),
    "Male": (0.50, 0.50, 0.0),
}

RATING_SMOOTHING_WINDOW = 20  # Frames for score smoothing

# --- ML Beauty Scorer ---
BEAUTY_PREDICT_INTERVAL = 5  # Run every Nth frame
BEAUTY_INPUT_SIZE = (224, 224)

# --- Display ---
WINDOW_NAME = "AnalFace - Facial Attractiveness Analyzer"
CAMERA_INDEX = 0
