"""Opt-in CPU tracker. One shared DeepTube pass, causal visual verification."""
from __future__ import annotations

import json
import math
from time import perf_counter as clock

import cv2
import numpy as np

from .deep_tube import engine as E
from .deep_tube.tracker import DeepTubeTracker, SharedState

P = E.P
OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def ridge_strength(img):
    """Strength of a horizontal specular streak common to multiple tube sections."""
    h = img.shape[0]
    z = cv2.resize(img, (12, h), interpolation=cv2.INTER_AREA).astype(np.float32)[:, 2:-2]
    d = z[3:-3] - .5 * (z[6:] + z[:-6])
    return float(np.median(d[h//5:-math.ceil(h/5)].max(axis=0)))


def evidence(img, p):
    """Dark body against a local surround. No assumption about lighting polarity outside it."""
    x, y = round(p.real), round(p.imag)
    h, w = img.shape
    if min(x, w-1-x) < 5 or min(y, h-1-y) < 4:
        return -100.
    ring = img[max(0, y-11):y+12, max(0, x-17):x+18]
    return cv2.mean(ring)[0] - cv2.mean(img[y-3:y+4, x-5:x+6])[0]


def reflected(img, p):
    """A very local highlight directly above a dark patch suggests a rim shadow."""
    x, y = round(p.real), round(p.imag)
    if not (8 <= x < img.shape[1]-8 and 8 <= y < img.shape[0]):
        return False
    stripe = img[max(0, y-12):y-1]
    profile = stripe[:, x-7:x+8].mean(axis=1)
    reference = stripe[:, ::8].mean(axis=1)
    return bool(np.max(profile-reference) > 29)


def foreground(diff, near, scale, expected):
    """Pick a compact component, then compute moments inside that component only."""
    mask = cv2.threshold(diff, 11, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, OPEN)
    best, pick = -1., None
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        if not 24 <= area <= 980 or min(w, h) < 5 or max(w, h) > 58:
            continue
        hull = np.zeros((h, w), np.uint8)
        cv2.drawContours(hull, [c], 0, 255, -1, offset=(-x, -y))
        patch = cv2.bitwise_and(diff[y:y+h, x:x+w], hull)
        m = cv2.moments(patch)
        if m['m00'] < 900:
            continue
        p = complex(x+m['m10']/m['m00'], y+m['m01']/m['m00'])
        if min(p.imag, diff.shape[0]-p.imag) < 4:
            continue
        signal = m['m00'] / max(area, 50)
        proximity = 0 if near is None else 1 / (1 + (abs(p-near)/scale)**2)
        score = min(signal, 80) * min(1., area/110) * (1+proximity)
        if expected:
            score *= .75 + .25*min(signal, expected)/max(signal, expected)
        if score > best:
            best = score
            (_, _), (a, b), angle = cv2.minAreaRect(c)
            pick = p, (a, b, angle), signal
    return pick


def small_spot(diff, img, where):
    """Recover resolved small, dark targets without relaxing the broad noise gate."""
    x, y = where
    h, w = img.shape
    if not (6 <= x < w-6 and 6 <= y < h-6):
        return
    patch = diff[y-5:y+6, x-5:x+6]
    if patch[5, 5] < 34 or evidence(img, complex(x, y)) < 10:
        return
    compact = cv2.threshold(patch, 21, 255, cv2.THRESH_TOZERO)[1]
    if not 8 <= cv2.countNonZero(compact) <= 44:
        return
    m = cv2.moments(compact)
    p = complex(x+m['m10']/m['m00']-5, y+m['m01']/m['m00']-5)
    return p, (5., 3., 0.), float(patch[5, 5])


class ReferenceMotion:
    """Track image features independent of the tube list and the animals' steps."""
    def __init__(self):
        self.last = self.points = None
        self.since = -10000

    def measure(self, gray, t):
        old, self.last = self.last, gray
        if old is None:
            return 0j
        if t-self.since >= 1400:
            self.since = t
            self.points = cv2.goodFeaturesToTrack(old, 160, .015, 19, blockSize=5)
        if self.points is None or len(self.points) < 8:
            return 0j
        points, ok, error = cv2.calcOpticalFlowPyrLK(
            old, gray, self.points, None, winSize=(13, 13), maxLevel=0,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 8, .015))
        valid = ((ok == 1) & (error < 10)).ravel()
        d = (points-self.points)[valid, 0]
        if len(d) < max(8, .55*len(points)):
            return 0j
        u, v = np.median(d, axis=0)
        keep = (np.abs(d - (u, v)).max(axis=1) < .32)
        if keep.sum() < .6*len(d) or math.hypot(u, v) > 4:
            return 0j
        if math.hypot(u, v) < .06:
            return 0j
        return complex(u, v)


class Tube:
    """Bounded per-tube state. A prediction never updates the observed trajectory."""
    def __init__(self):
        self.bg = self.last = self.time = self.seen = None
        self.appearance = self.stripe = 0.
        self.check_at = self.epoch = -10000

    def choose(self, t, img, main, second, dec, alt, info, variant):
        h, w = img.shape
        dt = 33 if self.time is None else max(1, t-self.time)
        self.time = t
        prob = dec[6]
        contrast = evidence(img, main)
        info['contrast'] = contrast
        if t >= self.epoch:
            self.epoch = t+1200
            self.stripe = ridge_strength(img)
        a = cv2.GaussianBlur(img, (5, 5), 1.1)
        if self.bg is None:
            self.bg = a.astype(np.float32)
        bg = cv2.convertScaleAbs(self.bg)
        change = cv2.subtract(bg, a)
        peak, where = cv2.minMaxLoc(change)[1::2]
        offset = cv2.mean(bg)[0] - cv2.mean(a)[0]
        if abs(offset) > 3:
            change = cv2.subtract(bg, a, dtype=cv2.CV_16S)
            change = cv2.convertScaleAbs(cv2.max(cv2.subtract(change, round(offset)), 0))
            peak, where = cv2.minMaxLoc(change)[1::2]
        age = 1e6 if self.seen is None else t-self.seen
        last = self.last if age <= 1100 else None
        scale = 15+min(age, 500)*.18
        gap = self.seen is None or age > dt
        jump = last is not None and abs(main-last) > scale
        remote = peak >= 18 and abs(complex(*where)-main) > 24
        outside = self.stripe < 12
        edge = min(main.real, w-main.real) < .12*w
        plausible = contrast > -20 and prob >= .5
        reason = []
        if gap:
            reason.append('start_or_return')
        if jump:
            reason.append('jump')
        if remote:
            reason.append('conflict')
        if prob < .66 or contrast < 4:
            reason.append('weak')
        if t >= self.check_at:
            reason.append('edge' if edge else 'audit')
        if outside and peak < 22:
            reason = []
        result = None
        cv = None
        source = 'none'
        if plausible and not outside:
            result, source = (main, dec[2:5]), 'network'
        if reason and variant != 'simple':
            start = clock()
            self.check_at = t+(250 if edge else 800)
            cv = foreground(change, last, scale, self.appearance) if peak >= 13 else None
            # Tiny foreground is susceptible to high-contrast edge motion.
            # Consult it only for uncertain network observations.
            if not cv and prob < .8 and peak >= 34 and variant != 'no_spot':
                cv = small_spot(change, img, where)
            if cv:
                q, shape, signal = cv
                info['local_cv'] = q
                if abs(main-q) <= 10 and contrast > -20:
                    result, source = (main, dec[2:5]), 'network'
                elif abs(second-q) <= 8 and evidence(img, second) > 2 and variant != 'no_alt':
                    result, source = (second, alt[2:5]), 'second'
                elif signal > 15 and (remote or jump or not plausible or outside):
                    result, source = (q, shape), 'contour'
                if result and abs(q-result[0]) < 10 and not jump and signal > 18:
                    self.appearance = .9*self.appearance+.1*signal if self.appearance else signal
            if last is not None and jump and (not cv or abs(cv[0]-main)>24):
                if abs(second-last)<scale and evidence(img, second)>3 and variant != 'no_alt':
                    result, source = (second, alt[2:5]), 'second'
                elif source == 'network' and contrast < 24:
                    result, source = None, 'none'
            if not cv and result and (gap or prob < .55) and prob < .8 and evidence(img, result[0]) < 10:
                result, source = None, 'none'
            if (source == 'network' and variant not in ('no_alt', 'no_rim') and
                    (gap or edge or jump) and evidence(img, second) > 22 and
                    reflected(img, main) and not reflected(img, second) and
                    (not cv or abs(main-cv[0]) > 15)):
                result, source = (second, alt[2:5]), 'second'
            if (result and (gap or jump) and variant != 'no_rim' and
                    (last is None or abs(last-result[0]) > scale) and
                    evidence(img, result[0]) > 34 and reflected(img, result[0])):
                result, source = None, 'none'
            if outside and not (cv and cv[2] > 24 and cv[0].real > 8 and cv[0].real < w-8):
                result, source = None, 'none'
            info['review'] = 1
            info['review_ms'] = (clock()-start)*1000
        info['reason'] = '+'.join(reason) or ('no_structure' if outside else 'consistent')
        info['source'] = source
        mask = None
        if result:
            self.last, self.seen = result[0], t
            if cv and abs(self.last-cv[0]) < 12:
                mask = np.full_like(a, 255)
                x, y = round(self.last.real), round(self.last.imag)
                mask[max(0, y-12):y+13, max(0, x-18):x+19] = 0
        cv2.accumulateWeighted(a, self.bg, -math.expm1(-dt/12000), mask=mask)
        return result


class HybridLocator(E.BatchLocator):
    def __init__(self, rects, variant):
        super().__init__(rects)
        self.variant = variant
        self.rects = rects
        self.state = [Tube() for _ in rects]
        self.motion = ReferenceMotion()

    def get(self, t, frame, slot):
        self.now = t
        return super().get(t, frame, slot)

    def _run(self, frame):
        if (frame.shape[1], frame.shape[0]) != E.FRAME_SIZE:
            raise ValueError('HybridTubeTracker requires 1280 x 960 input')
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._net.setInput(P.normalise(P.canvases_from_frame(gray, self._origins)))
        maps, presence = self._net.forward(['maps', 'presence'])
        self.forward_passes += 1
        dec = P.decode(maps, presence)
        start = clock()
        suppressed = maps.copy()
        for k, ix in enumerate(dec[:, 7]):
            j = int(ix) % maps.shape[3]
            suppressed[k, 0, :, max(0, j-4):j+5] = -100
        extra = clock()-start
        alt = P.decode(suppressed, presence)
        start = clock()
        shift = 0j if self.variant == 'no_shake' else self.motion.measure(gray, self.now)
        shake_ms = (clock()-start)*1000
        start = clock()
        self.details, self._results = [], []
        candidates = [2*(d[:, :2]+self._canvas_xy)+.5 for d in (dec, alt)]
        for k, (x, y, w, h) in enumerate(self.rects):
            u, v = (complex(*xy[k]) for xy in candidates)
            origin = complex(x, y)
            info = dict(nn_x=u.real, nn_y=u.imag, alt_x=v.real, alt_y=v.imag, review=0,
                        review_ms=0., shake_x=shift.real, shake_y=shift.imag)
            self.details.append(info)
            found = self.state[k].choose(self.now, gray[y:y+h, x:x+w], u-origin, v-origin,
                                         dec[k], alt[k], info, self.variant)
            if 'local_cv' in info:
                q = origin + info.pop('local_cv')
                info.update(cv_x=q.real, cv_y=q.imag)
            if not found:
                self._results.append(None)
                continue
            p, dims = found
            delta = p-self._prev[k] if self._last_seen[k] >= 0 else 0j
            step = abs(delta-shift) if self._last_seen[k] == self._batch-1 else 0.
            info['raw_step'] = abs(delta)
            self._prev[k], self._last_seen[k] = p, self._batch
            self._results.append(E.Detection(p.real, p.imag, *dims, step, dec[k, 6]))
        self._batch += 1
        ms = sum(d['review_ms'] for d in self.details)
        self.timing = dict(reviews=sum(d['review'] for d in self.details), review_ms=ms,
                           shake_ms=shake_ms, fusion_ms=(clock()-start+extra)*1000-ms)


class HybridTubeTracker(DeepTubeTracker):
    variant = 'full'

    @classmethod
    def make_shared_state(cls, rois):
        locator = HybridLocator([tuple(map(int, r.rectangle)) for r in rois], cls.variant)
        return SharedState(locator, {id(r): i for i, r in enumerate(rois)})

    @classmethod
    def model_info(cls):
        info = json.loads(super().model_info())
        info.update(variant=cls.variant, shake_correction='frame_features', presence_min='soft')
        return json.dumps(info)

    def _infer_position(self, t, max_time=700):
        return super()._infer_position(t, min(max_time, 700))
