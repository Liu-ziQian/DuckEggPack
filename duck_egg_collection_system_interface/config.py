import os

# Current directory is duck_egg_collection_system_interface
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

# Model and test images are in the current directory
YOLO_MODEL_PATH = os.path.join(CURRENT_DIR, "best.pt")
TEST_IMAGE_DIR = os.path.join(CURRENT_DIR, "test")

# Output directory is in the project root
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
