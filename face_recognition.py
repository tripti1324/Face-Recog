import cv2
import time
from datetime import datetime
import os
import pandas as pd
from collections import defaultdict

# Create necessary directories
os.makedirs("customer_photos", exist_ok=True)
os.makedirs("daily_reports", exist_ok=True)

# Initialize camera
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("Error: Could not open camera")
    exit()

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
if face_cascade.empty():
    print("Error: Could not load face detection model")
    exit()

# Customer tracking variables
total_customers = 0
current_customers_in_shop = 0
hourly_counts = defaultdict(int)
program_start_time = time.time()
last_report_time = time.time()

def save_daily_report():
    """Generate a CSV report of customer traffic"""
    if not hourly_counts:  # If no data yet
        print("No customer data to save yet")
        return
        
    df = pd.DataFrame({
        'Hour': list(hourly_counts.keys()),
        'Customer Count': list(hourly_counts.values())
    })
    today = datetime.now().strftime("%Y-%m-%d")
    report_path = f"daily_reports/report_{today}.csv"
    df.to_csv(report_path, index=False)
    print(f"\n📊 Daily report saved: {report_path}")

def draw_stats_panel(frame):
    """Draw information panel on the video feed"""
    # Main stats panel background
    cv2.rectangle(frame, (0, 0), (350, 130), (50, 50, 50), -1)
    
    # Current time
    now = datetime.now().strftime("%H:%M:%S")
    today = datetime.now().strftime("%Y-%m-%d")
    
    # Prepare statistics
    stats = [
        f"Date: {today} {now}",
        f"Total Today: {total_customers}",
        f"In Shop Now: {current_customers_in_shop}"
    ]
    
    # Handle peak hour display (only if we have data)
    if hourly_counts:
        peak_hour = max(hourly_counts, key=hourly_counts.get)
        stats.extend([
            f"Peak Hour: {peak_hour}:00",
            f"({hourly_counts[peak_hour]} customers)"
        ])
    else:
        stats.append("No peak hour data yet")
    
    # Display all statistics
    for i, stat in enumerate(stats):
        cv2.putText(frame, stat, (10, 30 + i*25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

try:
    while True:
        ret, frame = camera.read()
        if not ret:
            print("Error: Failed to capture frame")
            break

        # Get current time info
        current_time = time.time()
        current_hour = datetime.now().hour
        now = datetime.now()

        # Detect faces
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        # Update customer counts
        new_customer_count = len(faces)
        
        if new_customer_count != current_customers_in_shop:
            if new_customer_count > current_customers_in_shop:  # New customers
                added_customers = new_customer_count - current_customers_in_shop
                total_customers += added_customers
                
                # Save customer photos
                timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
                for i in range(added_customers):
                    cv2.imwrite(f"customer_photos/customer_{timestamp}_{i}.jpg", frame)
                print(f"New customers detected: +{added_customers}")

            current_customers_in_shop = new_customer_count
            hourly_counts[current_hour] = total_customers

        # Draw face boxes
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Draw statistics panel
        draw_stats_panel(frame)

        # Display live feed
        cv2.imshow("Smart Shop Monitor", frame)

        # Auto-save report every hour
        if current_time - last_report_time > 3600:  # 1 hour
            save_daily_report()
            last_report_time = current_time

        # Exit on 'Q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except Exception as e:
    print(f"Error occurred: {str(e)}")
finally:
    # Cleanup
    save_daily_report()
    camera.release()
    cv2.destroyAllWindows()
    print("Program exited cleanly")