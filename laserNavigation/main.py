import cv2
import numpy as np
import time
from collections import deque
from laser_detection import LaserDetector
from gesture_recognition import ToggleClickDetector
from mouse_control import MouseController

def main():
    print("Initializing components...")
    detector = LaserDetector()
    click_detector = ToggleClickDetector(min_off_time=0.2, max_off_time=0.8, min_on_time=0.1)
    mouse = MouseController()
    
    # Initialize Camera
    cap = cv2.VideoCapture(0)
    # Hint for lower latency: lower resolution (640x480)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    # Calibrating state variables
    calibrating = False
    calibration_pts = []
    
    # Drawing mode variables
    drawing_mode = False
    canvas = None
    
    # Trail / visualization history
    trail_pts = deque(maxlen=20)
    
    # FPS tracking
    prev_frame_time = time.time()
    
    print("\n--- Controls ---")
    print("Press 'k' to start 4-point calibration. Click Top-L, Top-R, Bot-R, Bot-L.")
    print("    -> During calibration, press SPACE to register the current laser position!")
    print("Press 'd' to toggle Air Drawing Mode.")
    print("Press 'c' to clear Drawing Canvas.")
    print("Press 'q' to Quit application.")
    
    # OpenCV mouse callback for manual calibration
    def on_mouse_click(event, x, y, flags, param):
        nonlocal calibrating, calibration_pts
        if event == cv2.EVENT_LBUTTONDOWN and calibrating:
            if len(calibration_pts) < 4:
                calibration_pts.append((x, y))
                print(f"Calibration point {len(calibration_pts)} added: ({x}, {y})")
                if len(calibration_pts) == 4:
                    print("Calibration complete. Applying Homography...")
                    detector.manual_calibration(calibration_pts)
                    print("Homography applied, calibration mode disabled automatically.")
                    calibrating = False

    cv2.namedWindow("Webcam Feed")
    cv2.setMouseCallback("Webcam Feed", on_mouse_click)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1) # Mirror image for intuitive control
        frame_h, frame_w, _ = frame.shape
        
        # Calculate FPS
        current_time = time.time()
        fps = int(1 / (current_time - prev_frame_time)) if (current_time - prev_frame_time) > 0 else 0
        prev_frame_time = current_time
        
        if canvas is None:
            canvas = np.zeros_like(frame)

        # Detect the laser
        laser_pos, mask = detector.find_laser(frame)
        is_laser_visible = laser_pos is not None
        
        # Toggle Click Logic
        if click_detector.update(is_laser_visible):
            # The Toggle sequence returned True (ON->OFF->ON inside the valid time window)
            mouse.single_click()
        
        # Manage Trailing Queue
        if is_laser_visible:
            trail_pts.appendleft(laser_pos)
        
        # Display calibration points
        for idx, pt in enumerate(calibration_pts):
            cv2.circle(frame, pt, 5, (0, 0, 255), -1)
            cv2.putText(frame, str(idx+1), (pt[0]+10, pt[1]+10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            
        # Draw calibration polygon if 4 points exist but no homography calculated yet
        if len(calibration_pts) == 4 and detector.homography_matrix is None:
            cv2.polylines(frame, [np.array(calibration_pts, np.int32)], True, (255, 0, 0), 2)
            
        if is_laser_visible:
            cv2.circle(frame, laser_pos, 8, (0, 255, 0), -1)
            
            # Map coordinates
            norm_x, norm_y = detector.map_to_screen(laser_pos[0], laser_pos[1], frame_w, frame_h)
            
            if drawing_mode:
                # Add to canvas
                cv2.circle(canvas, laser_pos, 4, (0, 255, 255), -1)
            else:
                # Move Mouse
                mouse.move_to_normalized(norm_x, norm_y)

        # Draw Trail on Frame
        for i in range(1, len(trail_pts)):
            if trail_pts[i-1] is None or trail_pts[i] is None:
                continue
            thickness = int(np.sqrt(20 / float(i + 1)) * 2)
            cv2.line(frame, trail_pts[i-1], trail_pts[i], (0, 255, 100), thickness)

        # Combine frame with canvas
        overlay = cv2.addWeighted(frame, 1, canvas, 0.7, 0)
        
        # Overlay Visualizations (FPS and State)
        cv2.putText(overlay, f"FPS: {fps}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        state_text = "ON" if is_laser_visible else "OFF"
        color = (0, 255, 0) if is_laser_visible else (0, 0, 255)
        cv2.putText(overlay, f"Laser: {state_text}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        if calibrating:
            cv2.putText(overlay, f"CALIBRATING ({len(calibration_pts)}/4)", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            cv2.putText(overlay, "Click or Point Laser & Press Space", (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

        # Show Output
        cv2.imshow("Webcam Feed", overlay)
        cv2.imshow("Laser Mask", mask)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('d'):
            drawing_mode = not drawing_mode
            state = "ON" if drawing_mode else "OFF"
            print(f"Drawing Mode toggled: {state}")
            if not drawing_mode:
                trail_pts.clear()
        elif key == ord('c'):
            canvas = np.zeros_like(frame)
            print("Canvas Cleared.")
        elif key == ord('k'):
            calibrating = not calibrating
            if calibrating:
                print("Calibration Mode ON. Click 4 corners or point laser and press Space.")
                calibration_pts = []
                detector.homography_matrix = None
            else:
                print("Calibration Mode OFF.")
        elif key == 32: # Spacebar
            if calibrating and is_laser_visible:
                if len(calibration_pts) < 4:
                    calibration_pts.append(laser_pos)
                    print(f"Laser Calibration point {len(calibration_pts)} added: {laser_pos}")
                    if len(calibration_pts) == 4:
                        print("Calibration complete via Laser. Applying Homography...")
                        detector.manual_calibration(calibration_pts)
                        print("Homography applied, calibration mode disabled automatically.")
                        calibrating = False

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
