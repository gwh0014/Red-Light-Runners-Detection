import cv2
import json
from ultralytics import YOLO
import numpy as np

# --- HELPER FUNCTION ---
def check_line_crossing(p1, p2, line_p1, line_p2):
    """
    Checks if the line segment from a car's previous position (p1) to its current position (p2)
    crosses a defined tripwire line (line_p1 to line_p2).
    This is a simplified check for being on opposite sides of an infinite line.
    """
    def get_line_side(point, line_p1, line_p2):
        return (point[0] - line_p1[0]) * (line_p2[1] - line_p1[1]) - (point[1] - line_p1[1]) * (line_p2[0] - line_p1[0])

    # Ensure points are not None
    if p1 is None or p2 is None:
        return False

    side1 = get_line_side(p1, line_p1, line_p2)
    side2 = get_line_side(p2, line_p1, line_p2)

    # If the signs are different, the points are on opposite sides, meaning a crossing occurred.
    if (side1 > 0 and side2 < 0) or (side1 < 0 and side2 > 0):
        return True
    return False

# ======================================================================================
# 1. MODEL & CONFIG LOADING
# ======================================================================================
try:
    with open('config.json', 'r') as f:
        config = json.load(f)
    video_path = config['video_source']
    light_model_path = config['light_model_path']
    line_pairs = config['line_pairs']
    print("Successfully loaded configuration from config.json")
except FileNotFoundError:
    print("Error: 'config.json' not found. Please run SetupDetectionAreas.py first.")
    exit()
except KeyError as e:
    print(f"Error: Missing key {e} in 'config.json'. Please run SetupDetectionAreas.py again.")
    exit()

vehicle_detector = YOLO('yolov10x.pt')
light_state_detector = YOLO(light_model_path)
cap = cv2.VideoCapture(video_path)

# --- Define class IDs ---
VEHICLE_CLASSES = [2, 5, 7] # COCO classes for car, bus, truck
STOP_LIGHT_CLASS = 2        # Your custom class ID for 'stop' from lisa.yaml

# ======================================================================================
# 2. STATE MANAGEMENT & MAIN LOOP
# ======================================================================================
# Dictionaries to store the state of tracked objects
last_positions = {}
tracked_violators = {} # Format: {track_id: "line_pair_name"}

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("End of video.")
        break

    # --- Dual Inference ---
    vehicle_results = vehicle_detector.track(source=frame, persist=True, tracker="bytetrack.yaml", classes=VEHICLE_CLASSES, verbose=False)
    light_results = light_state_detector.predict(source=frame, classes=[STOP_LIGHT_CLASS], verbose=False)
    annotated_frame = vehicle_results[0].plot()
    
    # Check if any red light is detected for any direction
    is_red_light_detected = len(light_results[0].boxes) > 0

    # --- Logic Layer ---
    if vehicle_results[0].boxes.id is not None:
        boxes = vehicle_results[0].boxes.xyxy.cpu().numpy()
        track_ids = vehicle_results[0].boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box
            current_pos = (int((x1 + x2) / 2), int(y2)) # Bottom center point

            if track_id in last_positions:
                last_pos = last_positions[track_id]
                
                # Loop through each defined line pair
                for pair in line_pairs:
                    entry_line = pair['entry']
                    exit_line = pair['exit']

                    # 1. CHECK FOR ENTRY LINE CROSSING
                    if check_line_crossing(last_pos, current_pos, entry_line[0], entry_line[1]):
                        # Only flag if the car is not already being tracked as a violator
                        if track_id not in tracked_violators:
                            # Check the light state at the moment of crossing
                            if is_red_light_detected:
                                tracked_violators[track_id] = pair['name']
                                # Mark potential violators with a yellow circle
                                cv2.circle(annotated_frame, current_pos, 10, (0, 255, 255), -1)

                    # 2. CHECK FOR EXIT LINE CROSSING
                    if check_line_crossing(last_pos, current_pos, exit_line[0], exit_line[1]):
                        # If this car was previously marked as a potential violator for THIS line pair
                        if track_id in tracked_violators and tracked_violators[track_id] == pair['name']:
                            print(f"VIOLATION CONFIRMED! Car ID: {track_id} crossed {pair['name']} on red.")
                            # Mark confirmed violators with a red circle
                            cv2.circle(annotated_frame, current_pos, 10, (0, 0, 255), -1)
                            # Remove from tracking to prevent multiple flags for the same crossing
                            del tracked_violators[track_id]

            # Update last known position for the next frame
            last_positions[track_id] = current_pos

    # --- Visualization ---
    for pair in line_pairs:
        # Draw Entry lines in Green
        cv2.line(annotated_frame, tuple(pair['entry'][0]), tuple(pair['entry'][1]), (0, 255, 0), 2)
        # Draw Exit lines in Red
        cv2.line(annotated_frame, tuple(pair['exit'][0]), tuple(pair['exit'][1]), (0, 0, 255), 2)

    cv2.imshow("Red Light Detector", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()