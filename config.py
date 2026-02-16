# Configuration module: defines paths, model selection, and transformation parameters
IN_VIDEO_PATH = "./data/vehicles.mp4"
OUT_VIDEO_PATH = "./data/vehicles_output.mp4"
YOLO_MODEL_PATH = "./models/VisDrone_YOLO_x2.pt"
LINE_Y = 480
SOURCE_POINTS = [[450, 300], [860, 300], [1900, 720], [-660, 720]]
WIDTH, HEIGHT = 25, 100
TARGET_POINTS = [[0, 0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]]
WINDOW_NAME = "Detection + Tracking + Counting + Speed Estimation"
