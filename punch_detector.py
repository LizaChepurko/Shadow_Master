from collections import deque

VIS_TH = 0.5           # רמת נראות מינימלית לנקודה
REACH_RANGE = 0.5
ZVEL_TH = 2.5          # מהירות התקדמות לעבר המצלמה (באורכי גו בשנייה)
HAND_GROWTH_TH = 1.35  # כף היד התגדלה פי כמה ביחס למינימום האחרון
ARM_DROP_TH = 0.25     # הזרוע התקצרה ביחס למקסימום האחרון
MIN_SIGNALS = 2        # כמה סימנים חייבים להופיע יחד (כולל forward)
COMBO_WINDOW = 0.18    # חלון זמן לשילוב הסימנים (שניות)
COOLDOWN = 0.45        # מינימום זמן בין שתי מכות באותה יד (שניות)
HISTORY_SEC = 1.0      # כמה שניות של היסטוריה שומרים
DEBUG = True

SIDES = {
    "left":  {"shoulder": 11, "elbow": 13, "wrist": 15, "index": 19},
    "right": {"shoulder": 12, "elbow": 14, "wrist": 16, "index": 20},
}


def dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


class ArmTracker:
    def __init__(self, side):
        self.side = side
        self.ids = SIDES[side]
        self.hist = deque()
        self.signal_hist = deque()
        self.last_punch_t = 0.0
        self.punch_count = 0
        self.calib = []
        self.calib_start = None
        self.base = None
        self.reach = 0.0

    def _sample_at(self, now, age):
        target = now - age
        found = None
        for s in self.hist:
            if s["t"] <= target:
                found = s
            else:
                break
        return found

    def update(self, P, lms, now, torso, size_px=None):
        ids = self.ids
        if any(lms[ids[k]].visibility < VIS_TH for k in ids):
            self.hist.clear()
            self.reach = 0.0
            return None

        s = P[ids["shoulder"]]
        e = P[ids["elbow"]]
        w = P[ids["wrist"]]
        ix = P[ids["index"]]

        arm_n = (dist(s, e) + dist(e, w)) / torso
        hand_n = (size_px / torso) if size_px is not None else dist(w, ix) / torso
        z_n = w[2] / torso

        # כיול: 3 שניות של תנוחת הגנה רגילה
        if self.base is None:
            if self.calib_start is None:
                self.calib_start = now
                print(f"[{self.side}] עמדי בתנוחת הגנה, מכייל...")
            self.calib.append(hand_n)
            if now - self.calib_start > 3 and len(self.calib) > 30:
                self.base = sorted(self.calib)[len(self.calib) // 2]
                print(f"[{self.side}] כיול הושלם, base={self.base:.3f}")
            self.reach = 0.0
            return None

        self.reach = max(0.0, min(1.0, (hand_n / self.base - 1) / REACH_RANGE))

        self.hist.append({"t": now, "z": z_n, "arm": arm_n, "hand": hand_n})
        while self.hist and now - self.hist[0]["t"] > HISTORY_SEC:
            self.hist.popleft()

        prev = self._sample_at(now, 0.08)
        zvel = 0.0
        if prev is not None:
            dt = now - prev["t"]
            if dt > 0:
                zvel = (z_n - prev["z"]) / dt * -1

        recent_hands = [x["hand"] for x in self.hist if now - x["t"] <= 0.5]
        min_hand = min(recent_hands)
        max_arm = max(x["arm"] for x in self.hist)

        sig = set()
        if zvel > ZVEL_TH:
            sig.add("forward")
        if min_hand > 0 and hand_n > min_hand * HAND_GROWTH_TH:
            sig.add("grow")
        if max_arm > 0 and arm_n < max_arm * (1 - ARM_DROP_TH):
            sig.add("shrink")

        if DEBUG and sig:
            print(f"[{self.side}] zvel={zvel:.2f} sig={sorted(sig)}")

        self.signal_hist.append((now, sig))
        while self.signal_hist and now - self.signal_hist[0][0] > COMBO_WINDOW:
            self.signal_hist.popleft()
        active = set().union(*(s_ for _, s_ in self.signal_hist))

        is_punch = (
            "forward" in active
            and len(active) >= MIN_SIGNALS
            and now - self.last_punch_t > COOLDOWN
        )
        if not is_punch:
            return None

        self.last_punch_t = now
        self.punch_count += 1
        self.signal_hist.clear()
        print(f"*** PUNCH {self.side} #{self.punch_count} strength={zvel:.2f}")
        return {"hand": self.side, "id": self.punch_count, "strength": round(zvel, 2)}


class PunchDetector:
    """עוטף את שתי הידיים. מחזיר רשימת מכות בלבד."""
    def __init__(self):
        self.trackers = {"left": ArmTracker("left"), "right": ArmTracker("right")}

    def update(self, P, lms, torso, now, hand_sizes):
        punches = []
        for side, tr in self.trackers.items():
            ev = tr.update(P, lms, now, torso, hand_sizes.get(side))
            if ev:
                punches.append(ev)
        return punches

    def reach_of(self, side):
        return self.trackers[side].reach