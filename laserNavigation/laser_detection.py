import cv2
import numpy as np

class LaserDetector:
    def __init__(self):
        # Green laser HSV ranges (can be tuned for your laser pointer)
        self.lower_green = np.array([40, 100, 200])
        self.upper_green = np.array([80, 255, 255])
        
        # Minimum intensity in the V channel inside the contour
        self.min_intensity = 240
        
        # Exponential moving average factor for smoothing
        self.alpha_ema = 0.5 
        # Dead zone in pixels to prevent micro-jitters
        self.dead_zone_px = 3
        
        self.last_centroid = None
        self.homography_matrix = None

    def find_laser(self, frame):
        """
        Detects the green laser in the BGR frame.
        Applies Blur, HSV thresholding, morphology, and brightness filtering.
        Returns the (x, y) coordinates on the frame, or None if not found.
        """
        # Apply Gaussian Blur to reduce high frequency noise
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        
        # 1. Convert to HSV
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        
        # 2. Mask filtering
        mask = cv2.inRange(hsv, self.lower_green, self.upper_green)
        
        # 3. Noise reduction using morphological operations
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # 4. Find the largest contour in the mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Sort by area
            largest_contour = max(contours, key=cv2.contourArea)
            
            # If the contour has some minimal area, investigate further
            area = cv2.contourArea(largest_contour)
            if area > 4: 
                # Create a mask for only this contour
                contour_mask = np.zeros(mask.shape, dtype=np.uint8)
                cv2.drawContours(contour_mask, [largest_contour], -1, 255, -1)
                
                # Check maximum brightness in the V channel within this contour
                v_channel = hsv[:, :, 2]
                max_val = cv2.minMaxLoc(v_channel, mask=contour_mask)[1]
                
                # Only accept if it's very bright (typical of a laser)
                if max_val >= self.min_intensity:
                    # Calculate moments for centroid
                    M = cv2.moments(largest_contour)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        
                        # 5. Smooth using EMA & Dead Zone
                        if self.last_centroid is None:
                            self.last_centroid = (cx, cy)
                        else:
                            # Apply Dead Zone
                            dist = np.hypot(cx - self.last_centroid[0], cy - self.last_centroid[1])
                            if dist > self.dead_zone_px:
                                smoothed_cx = int(self.alpha_ema * cx + (1 - self.alpha_ema) * self.last_centroid[0])
                                smoothed_cy = int(self.alpha_ema * cy + (1 - self.alpha_ema) * self.last_centroid[1])
                                self.last_centroid = (smoothed_cx, smoothed_cy)
                            # (If within dead zone, self.last_centroid remains unchanged)
                            
                        return self.last_centroid, mask
                    
        self.last_centroid = None
        return None, mask

    def manual_calibration(self, calibration_pts):
        """
        Computes a homography matrix from 4 calibration points to normalise coordinates.
        calibration_pts should be 4 corners of the functional screen projection:
        [Top-Left, Top-Right, Bottom-Right, Bottom-Left].
        """
        if len(calibration_pts) != 4:
            return False
            
        pts_src = np.array(calibration_pts, dtype=float)
        
        # Map source points to a standard normalized square [0,1]
        pts_dst = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0]
        ], dtype=float)
        
        h_matrix, status = cv2.findHomography(pts_src, pts_dst)
        self.homography_matrix = h_matrix
        return True

    def map_to_screen(self, frame_x, frame_y, frame_width, frame_height):
        """
        Maps frame coordinates to normalized [0, 1] screen coordinates.
        If homography is set, uses it. Otherwise falls back to direct frame scaling.
        """
        if self.homography_matrix is not None:
            # Transform using Homography
            pt = np.array([[[float(frame_x), float(frame_y)]]])
            transformed = cv2.perspectiveTransform(pt, self.homography_matrix)
            norm_x, norm_y = transformed[0][0]
            # Bounding limits
            norm_x = max(0.0, min(1.0, norm_x))
            norm_y = max(0.0, min(1.0, norm_y))
            return norm_x, norm_y
        else:
            # Direct proportional coordinate scaling
            norm_x = frame_x / float(frame_width)
            norm_y = frame_y / float(frame_height)
            return norm_x, norm_y
