# LaserNavigation

A highly responsive Python application that enables controlling a computer using a green laser pointer and a laptop webcam. It leverages OpenCV for tracking and Homography, and PyAutoGUI for universal Windows mouse control.

## Features
- **Laser Tracking**: Real-time HSV-based laser detection with moving average jitter smoothing.
- **Mouse Control**: Controls the computer cursor across the screen seamlessly.
- **Gesture Control**:
  - **Single Click**: Hover/stabilize the laser in one spot for roughly 0.5-1 seconds.
  - **Double Click (Shake)**: Quickly shake the laser back and forth on one axis.
  - **Right Click (Circle)**: Draw a small circle in the air with the laser.
- **Air Drawing Mode**: Track paths drawn in the air using a virtual canvas.
- **Four-Point Calibration**: Establish exact screen coordinates mapping from any camera angle using a 4-point homography calibration system.

## Setup Instructions

1. Ensure you have Python 3.8+ installed.
2. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Ensure no objects with brightly lit green hues are in the background for optimal performance.

## Usage

1. Run the application:
   ```bash
   python main.py
   ```
2. **Keyboard Controls** (Focus the 'Webcam Feed' OpenCV window first):
   - `k`: Toggle Calibration mode. Click 4 corners on the screen starting Top-Left, going clockwise.
   - `d`: Toggle Air Drawing Mode. Useful to visualize how the system sees your path tracking.
   - `c`: Clear Air Drawing canvas.
   - `q`: Quit.

## How Gesture Recognition Works (Mathematical Basis)

Gestures rely on analyzing a fast-updating history queue (`collections.deque` of length ~30 frames):
- **Single Click**: Analyzes the standard deviation ($\sigma$) of spatial coordinates over the window. If $\sigma_x < \epsilon$ and $\sigma_y < \epsilon$, the point is stationary.
- **Double Click**: Acts as a 1D shake detector. Calculates the discrete derivative (velocity) along X and Y axes ($v_x = x_t - x_{t-1}$). Evaluates zero-crossings mapping to structural direction shifts. If there are multiple changes in velocity sign, it qualifies as rapid back-and-forth wobble movement.
- **Right Click**: Extracts the geometric center point ($C_{x,y}$) of the buffer. Tracks the angular sweep of sequence coordinates using $\arctan2$ relative to the center. If points continuously sweep around creating roughly a $\ge 5.2 \text{rad}(300^\circ)$ circle in a monotonic fashion, it triggers.
