import json
import math
import os
import socket
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks import python as mp_python

from punch_detector import PunchDetector, SIDES, dist
from wing_flap import WingFlapDetector

# ---------- הגדרות ----------
CAM_INDEX = 0
FRAME_W, FRAME_H = 1280, 720
UNITY_ADDR = ("127.0.0.1", 5005)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "pose_landmarker_full.task")
HAND_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "hand_landmarker.task")
HAND_MATCH_DIST = 0.6

L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24
DRAW_LINKS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
              (11, 23), (12, 24), (23, 24)]


class LowPass:
    def __init__(self):
        self.y = None

    def __call__(self, x, a):
        self.y = x if self.y is None else a * x + (1 - a) * self.y
        return self.y


class OneEuro:
    """מחליק רעש. min_cutoff נמוך = יותר חלקות ויותר השהיה. beta = רגישות למהירות."""
    def __init__(self, min_cutoff=1.0, beta=0.05, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x = LowPass()
        self.dx = LowPass()
        self.t_prev = None

    def _alpha(self, cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.t_prev is None:
            self.t_prev = t
            self.dx(0.0, 1.0)
            return self.x(x, 1.0)
        dt = max(t - self.t_prev, 1e-3)
        self.t_prev = t
        dx = (x - self.x.y) / dt
        edx = self.dx(dx, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self.x(x, self._alpha(cutoff, dt))


def find_hand_for(wrist_xy, hands, torso):
    """בוחר את היד שהכי קרובה לשורש כף היד מה-Pose."""
    best, best_d = None, HAND_MATCH_DIST * torso
    for hd in hands:
        d = dist(wrist_xy, (hd["wx"], hd["wy"]))
        if d < best_d:
            best, best_d = hd, d
    return best


def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    pose_options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.PoseLandmarker.create_from_options(pose_options)

    hand_options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    hand_landmarker = vision.HandLandmarker.create_from_options(hand_options)

    punch = PunchDetector()
    flap = WingFlapDetector()
    filters = {i: (OneEuro(), OneEuro()) for i in range(33)}
    last_text, text_until = "", 0.0
    last_ts = 0

    # ספירת חבילות שנשלחו בפועל, מודפסת כל שנייה
    sent_total, sent_on, sent_last = 0, 0, time.time()

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            print("לא הצלחתי לקרוא מהמצלמה")
            break

        h, w = frame.shape[:2]
        now = time.time()
        ts = max(int(now * 1000), last_ts + 1)
        last_ts = ts

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, ts)
        hres = hand_landmarker.detect_for_video(mp_image, ts)

        hands = []
        for hl in hres.hand_landmarks:
            wx, wy = hl[0].x * w, hl[0].y * h
            kx, ky = hl[9].x * w, hl[9].y * h
            hands.append({"wx": wx, "wy": wy, "kx": kx, "ky": ky,
                          "size": dist((wx, wy), (kx, ky))})

        msg = {"t": now, "lw": [], "rw": [], "punches": [], "flap": flap.state()}

        if result.pose_landmarks:
            lms = result.pose_landmarks[0]
            P = {}
            for i, lm in enumerate(lms):
                fx = filters[i][0](lm.x, now)
                fy = filters[i][1](lm.y, now)
                P[i] = (fx * w, fy * h, lm.z * w)

            mid_sh = ((P[L_SHOULDER][0] + P[R_SHOULDER][0]) / 2,
                      (P[L_SHOULDER][1] + P[R_SHOULDER][1]) / 2)
            mid_hip = ((P[L_HIP][0] + P[R_HIP][0]) / 2,
                       (P[L_HIP][1] + P[R_HIP][1]) / 2)
            torso = dist(mid_sh, mid_hip)

            if torso > 20:
                positions = {}
                hand_sizes = {}
                for side in ("left", "right"):
                    wid = SIDES[side]["wrist"]
                    hand = find_hand_for(P[wid][:2], hands, torso)
                    if hand is not None:
                        positions[side] = (hand["kx"], hand["ky"])
                        hand_sizes[side] = hand["size"]
                    else:
                        positions[side] = (P[wid][0], P[wid][1])
                        hand_sizes[side] = None

                msg["punches"] = punch.update(P, lms, torso, now, hand_sizes)

                for side, key in (("left", "lw"), ("right", "rw")):
                    fx, fy = positions[side]
                    msg[key] = [fx / w, fy / h, round(punch.reach_of(side), 3)]

            msg["flap"] = flap.update_from_pose(P, lms, torso, now)

            for a, b in DRAW_LINKS:
                pa = (int(P[a][0]), int(P[a][1]))
                pb = (int(P[b][0]), int(P[b][1]))
                cv2.line(frame, pa, pb, (0, 255, 0), 2)
            for i in P:
                cv2.circle(frame, (int(P[i][0]), int(P[i][1])), 4, (0, 0, 255), -1)
        else:
            msg["flap"] = flap.reset()

        if msg["punches"]:
            last_text = " ".join(f"{p['hand'].upper()} PUNCH" for p in msg["punches"])
            text_until = now + 0.5

        # שליחה אחת בלבד. NaN לא נשלח, כי Unity לא יודע לפענח אותו
        try:
            payload = json.dumps(msg, allow_nan=False)
        except ValueError:
            print("[send] חבילה עם NaN, מדלג")
            payload = None

        if payload is not None:
            sock.sendto(payload.encode("utf-8"), UNITY_ADDR)

        # ספירה של מה שנשלח בפועל
        sent_total += 1
        if msg["flap"]["on"]:
            sent_on += 1
        if time.time() - sent_last >= 1.0:
            print(f"[send] נשלחו בשנייה: {sent_total}, מתוכן on=True: {sent_on}")
            sent_total, sent_on, sent_last = 0, 0, time.time()

        display = cv2.flip(frame, 1)
        if now < text_until:
            cv2.putText(display, last_text, (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        cv2.imshow("Shadow box - camera", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    hand_landmarker.close()
    sock.close()


if __name__ == "__main__":
    main()