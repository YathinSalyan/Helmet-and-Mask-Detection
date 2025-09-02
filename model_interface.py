import cv2
from ultralytics import YOLO
import os
import numpy as np
import imageio.v3 as iio

# Load the YOLO model once
model = YOLO("best.pt")  # This should be your trained model path
streaming = False
clss = 0

def web_detection(path_x):
    global streaming, clss
    cap = cv2.VideoCapture(path_x)

    if not cap.isOpened():
        print(f"Error: Cannot open video file {path_x}")
        return

    while streaming:
        success, frame = cap.read()
        if not success:
            print("End of video stream or cannot read frame.")
            break

        # Run YOLO inference
        results = model(frame)

        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                
                # Get class ID and confidence
                cls_id = int(box.cls[0].item())
                conf = box.conf[0].item()
                clss = cls_id


                # Get class name from model
                class_name = model.names[cls_id] if model.names else str(cls_id)
                print(f"Detected: {class_name} ({conf:.2f})")


                # Draw box and label
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 225, 225), 2)
                label = f'{class_name} | {conf:.2f}'
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()
    
    
# def video_detection_stream(path_x):
#     cap = cv2.VideoCapture(path_x)

#     if not cap.isOpened():
#         print(f"Error: Cannot open video file {path_x}")
#         return

#     while True:
#         success, frame = cap.read()
#         if not success:
#             break

#         results = model(frame)

#         for result in results:
#             boxes = result.boxes
#             for box in boxes:
#                 x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
#                 cls_id = int(box.cls[0].item())
#                 conf = box.conf[0].item()
#                 class_name = model.names[cls_id] if model.names else str(cls_id)

#                 cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 225, 225), 2)
#                 label = f'{class_name} | {conf:.2f}'
#                 cv2.putText(frame, label, (x1, y1 - 10),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

#         # Encode processed frame as JPEG
#         ret, buffer = cv2.imencode('.jpg', frame)
#         frame = buffer.tobytes()

#         yield (b'--frame\r\n'
#                b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

#     cap.release()




# def video_detection(path_x):
#     cap = cv2.VideoCapture(path_x)

#     if not cap.isOpened():
#         print(f"Error: Cannot open video file {path_x}")
#         return None

#     width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#     fps = cap.get(cv2.CAP_PROP_FPS)

#     output_path = path_x.replace(".mp4", "_output.mp4")
#     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#     out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

#     while True:
#         success, frame = cap.read()
#         if not success:
#             break

#         results = model(frame)

#         for result in results:
#             boxes = result.boxes
#             for box in boxes:
#                 x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
#                 cls_id = int(box.cls[0].item())
#                 conf = box.conf[0].item()
#                 class_name = model.names[cls_id] if model.names else str(cls_id)

#                 cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 225, 225), 2)
#                 label = f'{class_name} | {conf:.2f}'
#                 cv2.putText(frame, label, (x1, y1 - 10),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

#         out.write(frame)

#     cap.release()
#     out.release()
#     return output_path




def video_detection(path_x):
    cap = cv2.VideoCapture(path_x)

    if not cap.isOpened():
        print(f"❌ Error: Cannot open video file {path_x}")
        return None

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))    # 852
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # 480
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1:
        fps = 25

    output_filename = os.path.basename(path_x).replace('.mp4', '_output.mp4')
    output_path = os.path.join('static', 'videos', output_filename)

    frames = []
    frame_count = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame_count += 1

        # Run detection
        results = model(frame)  # YOLOv8 resizes internally
        result = results[0]

        # Draw detections on original frame
        if result.boxes:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cls_id = int(box.cls[0].item())
                conf = box.conf[0].item()
                class_name = model.names[cls_id] if hasattr(model, 'names') else str(cls_id)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f'{class_name} | {conf:.2f}'
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Force size match
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height))

        # Convert to RGB for imageio
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(rgb_frame)

        print(f"✅ Writing frame {frame_count} — shape: {frame.shape}")

    cap.release()

    # Save using imageio
    iio.imwrite(output_path, frames, fps=fps, codec='libx264')

    print(f"[🎉] Done: saved video to {output_path}")
    return output_path
