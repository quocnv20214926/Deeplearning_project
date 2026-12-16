"""[Owner: TV1] Shared UCF-Crime data constants."""

NORMAL = "NormalVideos"
# class_id 0 = Normal, so the binary anomaly label = (class_id > 0)
CLASSES = [
    NORMAL, "Abuse", "Arrest", "Arson", "Assault", "Burglary", "Explosion", "Fighting",
    "RoadAccidents", "Robbery", "Shooting", "Shoplifting", "Stealing", "Vandalism",
]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

SOURCE_SIZE = 64  # Kaggle version: 64x64 images
