import cv2
import json
import numpy as np

# Global variables
points = []
lines = []
current_line = []
current_frame = None

def mouse_callback(event, x, y, flags, param):
    """Mouse callback function to draw lines."""
    global current_frame, points, current_line

    if event == cv2.EVENT_LBUTTONDOWN:
        # Add the clicked point to the current line
        current_line.append((x, y))
        cv2.circle(current_frame, (x, y), 5, (0, 0, 255), -1)

        # If the line has two points, draw it and add to the list of lines
        if len(current_line) == 2:
            lines.append(current_line.copy())
            cv2.line(current_frame, current_line[0], current_line[1], (0, 255, 0), 2)
            print(f"Line {len(lines)} defined.")
            current_line.clear()
        
        cv2.imshow("Setup Tool", current_frame)

def main():
    """Main function to run the setup tool."""
    global current_frame, lines, current_line

    video_path = input("Enter the path to your video file: ")
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: Could not open video file at '{video_path}'")
        return

    success, current_frame = cap.read()
    if not success: return
    
    original_frame = current_frame.copy()

    cv2.namedWindow("Setup Tool")
    cv2.setMouseCallback("Setup Tool", mouse_callback)

    print("\n" + "="*50)
    print("INSTRUCTIONS:")
    print("1. Click two points to define the FIRST line (e.g., North-South Entry).")
    print("2. Click two more points to define the SECOND line (e.g., North-South Exit).")
    print("3. Continue defining lines in Entry/Exit pairs.")
    print("4. You must define an even number of lines (pairs).")
    print("\n   Press 's' to save the line pairs to config.json.")
    print("   Press 'r' to reset.")
    print("   Press 'q' to quit.")
    print("="*50 + "\n")

    while True:
        cv2.imshow("Setup Tool", current_frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        
        elif key == ord('s'):
            if len(lines) == 0 or len(lines) % 2 != 0:
                print("Error: You must define an even number of lines to create pairs.")
            else:
                line_pairs = []
                for i in range(0, len(lines), 2):
                    pair_name = input(f"Enter a name for the pair of Line {i+1} and Line {i+2} (e.g., 'North-South'): ")
                    line_pairs.append({
                        "name": pair_name,
                        "entry": lines[i],
                        "exit": lines[i+1]
                    })

                config_data = {
                    "video_source": video_path,
                    "light_model_path": "best.pt", # Add your model path here
                    "line_pairs": line_pairs
                }
                with open("config.json", "w") as f:
                    json.dump(config_data, f, indent=2)
                print(f"Success! Configuration saved to config.json with {len(line_pairs)} line pair(s).")
                break
        
        elif key == ord('r'):
            lines, current_line = [], []
            current_frame = original_frame.copy()
            print("Lines reset.")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()