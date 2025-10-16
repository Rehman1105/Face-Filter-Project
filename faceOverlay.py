import cv2
import numpy as np
import os

# paths
models_folder = os.path.join(os.path.dirname(__file__), "models")
prototxt_path = os.path.join(models_folder, "deploy.prototxt")
model_path = os.path.join(models_folder, "res10_300x300_ssd_iter_140000.caffemodel")
lbf_model_path = os.path.join(os.path.dirname(__file__), "lbfmodel.yaml")

# load face detector
net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)

# setup facemark
facemark = cv2.face.createFacemarkLBF()
facemark.loadModel(lbf_model_path)

# read the overlay image
overlay_img = cv2.imread("mask7.png", cv2.IMREAD_UNCHANGED)
if overlay_img is None:
    print("Error: Could not load mask.png")
    exit()

overlay_img = cv2.flip(overlay_img, 0)  # flip if it's upside down

# open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

print("Press 'q' to quit.")

prev_pts = None
alpha_smooth = 0.3  # for smoothing movement

scale_factor = 3.3     # make mask bigger
forehead_shift_factor = 0.2  # move mask a bit up

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # mirror it
    h, w = frame.shape[:2]

    # detect faces
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300,300)), 1.0,
                                 (300,300), (104.0,177.0,123.0))
    net.setInput(blob)
    detections = net.forward()

    faces_rects = []
    for i in range(detections.shape[2]):
        conf = detections[0,0,i,2]
        if conf > 0.5:
            box = detections[0,0,i,3:7]*np.array([w,h,w,h])
            x1,y1,x2,y2 = box.astype(int)
            faces_rects.append((x1,y1,x2-x1,y2-y1))

    if len(faces_rects) > 0:
        faces_array = np.array(faces_rects, dtype=np.int32)
        ok, landmarks_all = facemark.fit(frame, faces_array)

        if ok:
            for rect, landmarks in zip(faces_array, landmarks_all):
                landmarks = landmarks[0]

                # head pose math
                image_points = np.array([
                    landmarks[30],  # nose
                    landmarks[8],   # chin
                    landmarks[36],  # left eye
                    landmarks[45],  # right eye
                    landmarks[48],  # left mouth
                    landmarks[54]   # right mouth
                ], dtype=np.float64)

                model_points = np.array([
                    (0.0,0.0,0.0),
                    (0.0,-330.0,-65.0),
                    (-225.0,170.0,-135.0),
                    (225.0,170.0,-135.0),
                    (-150.0,-150.0,-125.0),
                    (150.0,-150.0,-125.0)
                ], dtype=np.float64)

                focal_length = w
                center = (w//2,h//2)
                cam_matrix = np.array([[focal_length,0,center[0]],
                                       [0,focal_length,center[1]],
                                       [0,0,1]], dtype=np.float64)
                dist_coeffs = np.zeros((4,1))

                success, rot_vec, trans_vec = cv2.solvePnP(model_points, image_points, cam_matrix, dist_coeffs)
                rot_mat, _ = cv2.Rodrigues(rot_vec)

                # full face rect
                pts = np.array(landmarks, dtype=np.float32)
                hull = cv2.convexHull(pts)
                x, y, w_box, h_box = cv2.boundingRect(hull)

                # overlay corners
                h_ov, w_ov = overlay_img.shape[:2]
                overlay_pts_3d = np.array([
                    [-w_ov/2, -h_ov/2, 0],
                    [w_ov/2, -h_ov/2, 0],
                    [w_ov/2, h_ov/2, 0],
                    [-w_ov/2, h_ov/2, 0]
                ], dtype=np.float64)

                projected_pts = []
                for pt in overlay_pts_3d:
                    pt_rot = rot_mat @ pt.reshape(3,1) + trans_vec
                    x_proj = (pt_rot[0]/pt_rot[2])*focal_length + center[0]
                    y_proj = (pt_rot[1]/pt_rot[2])*focal_length + center[1]
                    projected_pts.append([x_proj[0], y_proj[0]])
                projected_pts = np.float32(projected_pts)

                # make mask bigger and move up
                center_x = projected_pts[:,0].mean()
                center_y = projected_pts[:,1].mean()
                projected_pts = (projected_pts - np.array([center_x, center_y])) * scale_factor + np.array([center_x, center_y])
                forehead_offset = -h_box * forehead_shift_factor
                projected_pts[:,1] += forehead_offset

                # smooth movement
                if prev_pts is not None:
                    projected_pts = alpha_smooth*projected_pts + (1-alpha_smooth)*prev_pts
                prev_pts = projected_pts

                # warp the mask
                overlay_corners = np.float32([
                    [0,0],
                    [w_ov,0],
                    [w_ov,h_ov],
                    [0,h_ov]
                ])
                M = cv2.getPerspectiveTransform(overlay_corners, projected_pts)
                warped_overlay = cv2.warpPerspective(overlay_img, M, (w,h), borderMode=cv2.BORDER_TRANSPARENT)

                # blend it in
                alpha_overlay = warped_overlay[:,:,3]/255.0
                alpha_frame = 1.0 - alpha_overlay
                for c in range(3):
                    frame[:,:,c] = alpha_overlay*warped_overlay[:,:,c] + alpha_frame*frame[:,:,c]

    cv2.imshow("3D Full Face Overlay", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()