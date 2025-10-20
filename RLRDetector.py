import cv2
import json
from ultralytics import YOLO
import numpy as np
from shapely.geometry import Point, Polygon


# MAIN LOGIC CELL

# ======================================================================================
# 1. MODEL LOADING - Load both of your expert models
# ======================================================================================
# Model A: A pre-trained YOLOv10, used as-is for vehicle detection and tracking.
vehicle_detector = YOLO('yolov10x.pt')

# Model B: This will be your custom-trained traffic light state detector.
# FOR NOW, we'll just use another YOLOv10 model as a placeholder.
# LATER, you will replace this with the 'best.pt' file from your DriveU training.
light_state_detector = YOLO('best.pt')

# ======================================================================================
# 2. SETUP - Video path and your "Zone of Interest"
# ======================================================================================
# --- Upload a video to your Colab session and put the path here ---
# --- LOAD CONFIGURATION FROM FILE ---
try:
    with open('config.json', 'r') as f:
        config = json.load(f)
    video_path = config['video_source']
    zone_polygon = np.array(config['zone_polygon'])
    print("Successfully loaded configuration from config.json")
except FileNotFoundError:
    print("Error: 'config.json' not found. Please run SetupDetectionAreas.py first to create it.")
    exit() # Exit the script if the config file is missing


cap = cv2.VideoCapture(video_path)

# --- Define the polygon for your intersection zone ---
# IMPORTANT: You will need to adjust these pixel coordinates to match your video.
# zone_polygon = np.array([
#     [100, 400], [800, 400], [800, 600], [100, 600]
# ])
zone = Polygon(zone_polygon)

# Check if the video opened successfully
if not cap.isOpened():
    print("Error: Could not open video.")
else:
    # ======================================================================================
    # 3. VIDEO PROCESSING LOOP - Read the video frame by frame
    # ======================================================================================
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break # Break the loop if the video has ended

        # ======================================================================================
        # 4. DUAL INFERENCE - Run both models on the current frame
        # ======================================================================================
        # Model A tracks vehicles
        vehicle_results = vehicle_detector.track(source=frame, persist=True, tracker="bytetrack.yaml", classes=[2, 5, 7]) # classes for car, bus, truck

        # Model B detects traffic light states
        light_results = light_state_detector.predict(source=frame, classes=[2]) # class for traffic light

        # Get a clean frame to draw on
        annotated_frame = vehicle_results[0].plot()

        # ======================================================================================
        # 5. LOGIC LAYER - Fuse the results from both models
        # ======================================================================================
        # First, find where the red lights are from the second model's output
        # NOTE: This placeholder logic just checks for any "traffic light" (class 9).
        # You will update this logic to check for your specific 'red_light' class after training.
        is_red_light_detected = False
        for box in light_results[0].boxes:
            if int(box.cls) == 2: # Check if a traffic light is detected
                is_red_light_detected = True
                # Optional: Draw a box around the detected traffic light for debugging
                x1_light, y1_light, x2_light, y2_light = map(int, box.xyxy[0])
                cv2.rectangle(annotated_frame, (x1_light, y1_light), (x2_light, y2_light), (255, 255, 0), 2) # Cyan box

        # Now, check each tracked car from the first model's output
        if vehicle_results[0].boxes.id is not None:
            boxes = vehicle_results[0].boxes.xyxy.cpu()
            track_ids = vehicle_results[0].boxes.id.int().cpu().tolist()

            for box, track_id in zip(boxes, track_ids):
                # Get the bottom center point of the car's bounding box
                x1, y1, x2, y2 = box
                bottom_center = Point(int((x1 + x2) / 2), int(y2))

                # Check if the car's bottom center point is inside the zone
                if zone.contains(bottom_center):
                    # VIOLATION LOGIC: If a car is in the zone AND a red light is detected
                    if is_red_light_detected:
                        # Mark this car as a violator
                        cv2.circle(annotated_frame, (int(bottom_center.x), int(bottom_center.y)), 10, (0, 0, 255), -1) # Red circle
                        print(f"VIOLATION DETECTED! Car ID: {track_id} has entered the zone during a red light.")


        # Draw the zone on the frame for visualization
        cv2.polylines(annotated_frame, [zone_polygon], isClosed=True, color=(0, 255, 0), thickness=2)

        # Display the final annotated frame
        cv2.imshow("Red Light Detector", annotated_frame)

        # Allow breaking the loop with the 'q' key (for local execution)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

# Release resources
cap.release()
cv2.destroyAllWindows()

