import math
from collections import deque

VIS_SHOULDER = 0.3     # נראות לכתפיים. בלעדיהן אין חישוב
VIS_WRIST = 0.15       # נראות לפרק יד. נמוכה, כי פרקים בקצה המסגרת נראים עם ערך נמוך
VIS_ELBOW = 0.15       # נראות למרפק. גיבוי כשהפרק לא נראה
MIN_TORSO_PX = 20
MAX_GAP = 1.0          # רק אחרי שנייה בלי שלד תקין מאפסים הכול
DEBUG_FLAP = True


class WingFlapDetector:
    """
    נפנוף: שתי ידיים עולות ויורדות יחד, שוב ושוב. נספר בחלון קצר.
    דהייה: ידיים יציבות בגובה הכתפיים, בלי נפנוף. מכונת מצבים עם השהיה לכניסה וליציאה.
    איבוד זיהוי קצר לא מאפס את החלונות.
    """
    def __init__(self,
                 # --- נפנוף ---
                 min_amp=0.15,
                 hyst=0.2,
                 sync_ratio=0.4,
                 min_switch=0.08,
                 window=1.2,
                 flap_window=1.0,
                 min_cycles=1,
                 hold=0.25,
                 full_cps=1.5,
                 rise_rate=6.0,
                 fall_rate=2.5,
                 # --- דהייה ---
                 glide_y_min=-0.6,    # ממוצע הגובה חייב להיות בטווח הזה (ביחס לאורך הגו)
                 glide_y_max=0.6,
                 glide_still=0.2,     # כמה הידיים יכולות לזוז בחלון ועדיין להיחשב יציבות
                 glide_win=0.5,       # אורך חלון היציבות (שניות)
                 glide_in=0.2,        # כמה זמן יציבות נדרש כדי להיכנס לדהייה
                 glide_out=0.3):      # כמה זמן אי-יציבות נדרש כדי לצאת מדהייה
        self.min_amp = min_amp
        self.hyst = hyst
        self.sync_ratio = sync_ratio
        self.min_switch = min_switch
        self.window = window
        self.flap_window = flap_window
        self.min_cycles = min_cycles
        self.hold = hold
        self.full_cps = full_cps
        self.rise_rate = rise_rate
        self.fall_rate = fall_rate

        self.glide_y_min = glide_y_min
        self.glide_y_max = glide_y_max
        self.glide_still = glide_still
        self.glide_win = glide_win
        self.glide_in = glide_in
        self.glide_out = glide_out

        self.pos = None
        self.last_switch_t = None
        self.last_on_t = None
        self.samples = deque()           # (זמן, y ממוצע, yl, yr) לחלון הנפנוף
        self.switches = deque()
        self.total_switches = 0
        self.energy = 0.0
        self.flapping = False

        self.glide_samples = deque()     # (זמן, y ממוצע, yl, yr) לחלון הדהייה
        self.gliding = False
        self.glide_ok_since = None
        self.glide_bad_since = None

        self.last_t = None
        self.last_valid_t = None
        self.resets = 0
        self.invalid_frames = 0
        self.last_debug_t = 0.0
        self.last_vis_t = 0.0

    # ---------- עיבוד פריים תקין ----------
    def update(self, yl, yr, now):
        dt = 0.0 if self.last_t is None else max(0.0, now - self.last_t)
        self.last_t = now

        y = (yl + yr) / 2
        self.samples.append((now, y, yl, yr))
        while self.samples and now - self.samples[0][0] > self.window:
            self.samples.popleft()

        ys = [s[1] for s in self.samples]
        ls = [s[2] for s in self.samples]
        rs = [s[3] for s in self.samples]
        amp_l = max(ls) - min(ls) if ls else 0.0
        amp_r = max(rs) - min(rs) if rs else 0.0
        amp = (amp_l + amp_r) / 2

        big, small = max(amp_l, amp_r), min(amp_l, amp_r)
        synced = big > 0 and small >= self.sync_ratio * big

        # --- נפנוף ---
        if len(ys) >= 3 and amp >= self.min_amp and synced:
            mid = (max(ys) + min(ys)) / 2
            band = self.hyst * amp
            target = None
            if y > mid + band:
                target = "down"
            elif y < mid - band:
                target = "up"

            if target is not None and target != self.pos:
                enough_time = (self.last_switch_t is None
                               or now - self.last_switch_t >= self.min_switch)
                if enough_time:
                    if self.pos is not None:
                        self.switches.append(now)
                        self.total_switches += 1
                    self.pos = target
                    self.last_switch_t = now

        while self.switches and now - self.switches[0] > self.flap_window:
            self.switches.popleft()

        if len(self.switches) >= 2 * self.min_cycles:
            self.last_on_t = now
        self.flapping = self.last_on_t is not None and now - self.last_on_t <= self.hold

        if self.flapping:
            cycles_per_sec = (len(self.switches) / 2) / self.flap_window
            target_energy = min(1.0, max(0.3, cycles_per_sec / self.full_cps))
        else:
            target_energy = 0.0
        rate = self.rise_rate if target_energy > self.energy else self.fall_rate
        self.energy += (target_energy - self.energy) * (1.0 - math.exp(-rate * dt))

        # --- דהייה ---
        self._update_glide(yl, yr, now)

        if DEBUG_FLAP and now - self.last_debug_t >= 0.5:
            self.last_debug_t = now
            print(f"[flap] yl={yl:+.2f} yr={yr:+.2f} amp={amp:.2f} synced={synced} "
                  f"switches={len(self.switches)} on={self.flapping} "
                  f"energy={self.energy:.2f} glide={self.gliding} "
                  f"invalid={self.invalid_frames} resets={self.resets}")

        return self.state()

    def _update_glide(self, yl, yr, now):
        """דהייה: ידיים יציבות בגובה הנכון, ולא בזמן נפנוף. יציאה רק אחרי glide_out שניות."""
        self.glide_samples.append((now, (yl + yr) / 2, yl, yr))
        while self.glide_samples and now - self.glide_samples[0][0] > self.glide_win:
            self.glide_samples.popleft()

        ok = False
        if len(self.glide_samples) >= 3 and now - self.glide_samples[0][0] >= 0.25:
            ys = [s[1] for s in self.glide_samples]
            ls = [s[2] for s in self.glide_samples]
            rs = [s[3] for s in self.glide_samples]
            still = max(max(ls) - min(ls), max(rs) - min(rs)) <= self.glide_still
            mean_y = sum(ys) / len(ys)
            level = self.glide_y_min <= mean_y <= self.glide_y_max
            ok = still and level and not self.flapping

        if ok:
            self.glide_bad_since = None
            if self.glide_ok_since is None:
                self.glide_ok_since = now
            if not self.gliding and now - self.glide_ok_since >= self.glide_in:
                self.gliding = True
        else:
            self.glide_ok_since = None
            if self.glide_bad_since is None:
                self.glide_bad_since = now
            if self.gliding and now - self.glide_bad_since >= self.glide_out:
                self.gliding = False

    # ---------- נקודת הכניסה מ-main.py ----------
    def update_from_pose(self, P, lms, torso, now):
        if torso < MIN_TORSO_PX:
            return self._invalid(now, lms)
        if lms[11].visibility < VIS_SHOULDER or lms[12].visibility < VIS_SHOULDER:
            return self._invalid(now, lms)

        pts = []
        for shoulder, wrist, elbow in ((11, 15, 13), (12, 16, 14)):
            if lms[wrist].visibility >= VIS_WRIST:
                idx = wrist
            elif lms[elbow].visibility >= VIS_ELBOW:
                idx = elbow                      # גיבוי: המרפק נשאר בתוך המסגרת כשהפרק יוצא
            else:
                return self._invalid(now, lms)
            pts.append((P[idx][1] - P[shoulder][1]) / torso)

        self.last_valid_t = now
        return self.update(pts[0], pts[1], now)

    def _invalid(self, now, lms=None):
        """פריים לא תקין. איפוס רק אם זה נמשך יותר מ-MAX_GAP שניות."""
        self.invalid_frames += 1
        if DEBUG_FLAP and lms is not None and now - self.last_vis_t >= 0.5:
            self.last_vis_t = now
            print(f"[vis] sh={lms[11].visibility:.2f}/{lms[12].visibility:.2f} "
                  f"wr={lms[15].visibility:.2f}/{lms[16].visibility:.2f} "
                  f"el={lms[13].visibility:.2f}/{lms[14].visibility:.2f}")
        if self.last_valid_t is None or now - self.last_valid_t > MAX_GAP:
            return self.reset()
        return self.state()

    def state(self):
        return {"on": self.flapping,
                "energy": round(self.energy, 3),
                "count": self.total_switches // 2,
                "glide": self.gliding}

    def reset(self):
        self.resets += 1
        self.pos = None
        self.last_switch_t = None
        self.last_on_t = None
        self.last_valid_t = None
        self.glide_ok_since = None
        self.glide_bad_since = None
        self.gliding = False
        self.samples.clear()
        self.switches.clear()
        self.glide_samples.clear()
        self.flapping = False
        self.energy = 0.0
        self.last_t = None
        return self.state()