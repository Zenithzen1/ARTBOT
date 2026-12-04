"""Synthetic benchmark scenes whose ideal drawing is known exactly.

Every scene is painted from vector geometry, so the drawing it should become
is known: the centre lines of its thin ink lines and the outlines of its flat
or shaded regions (where neighbouring regions differ by at least
IDEAL_MIN_DE in Lab). Degraded copies (noise, blur, JPEG, low contrast,
inverted) keep the clean scene's ideal: the plot should not change.

A scene is 1600 x 1000 px, the usable board at 1 px = 1 mm, painted at
SUPERSAMPLE x and reduced (anti-aliased edges, like a photo or a scan).

    scene = make("logo_flat")
    scene.image        # BGR uint8
    scene.ideal_lines  # list of (N, 2) float arrays, image px: the ideal G-code's strokes
    scene.ideal_mask   # bool image: ideal lines and region outlines, 1 px wide
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

W, H = 1600, 1000
SUPERSAMPLE = 2
IDEAL_MIN_DE = 12.0          # region outlines with less contrast are not part of the ideal drawing
SHIFT = 4                    # sub-pixel drawing


@dataclass
class Scene:
    name: str
    genre: str
    image: np.ndarray
    ideal_lines: list
    ideal_mask: np.ndarray
    notes: str = ""
    meta: dict = field(default_factory=dict)


class Canvas:
    """Paints regions and ink lines at SUPERSAMPLE x and keeps the ideal."""

    def __init__(self, bg=(255, 255, 255)):
        s = SUPERSAMPLE
        self.img = np.zeros((H * s, W * s, 3), np.uint8)
        self.img[:] = bg
        self.label = np.zeros((H * s, W * s), np.int32)
        self.lines = []          # ideal centre lines, final px
        self.extra_ideal = np.zeros((H, W), bool)   # ideal centre lines given as a raster (text skeletons)
        self.line_mask = np.zeros((H * s, W * s), bool)
        self.next = 1

    @staticmethod
    def _pts(pts):
        p = np.asarray(pts, float) * SUPERSAMPLE * (1 << SHIFT)
        return np.round(p).astype(np.int32).reshape(-1, 1, 2)

    def region(self, mask_or_poly, colour):
        """A flat (colour = BGR) or shaded (colour = H x W x 3 float image, final size) region."""
        s = SUPERSAMPLE
        if isinstance(mask_or_poly, np.ndarray) and mask_or_poly.dtype == bool:
            m = cv2.resize(mask_or_poly.astype(np.uint8), (W * s, H * s), interpolation=cv2.INTER_NEAREST) > 0
        else:
            m8 = np.zeros((H * s, W * s), np.uint8)
            cv2.fillPoly(m8, [self._pts(mask_or_poly)], 1, cv2.LINE_8, SHIFT)
            m = m8 > 0
        if isinstance(colour, np.ndarray) and colour.ndim == 3:
            big = cv2.resize(colour.astype(np.float32), (W * s, H * s), interpolation=cv2.INTER_LINEAR)
            self.img[m] = np.clip(big[m], 0, 255).astype(np.uint8)
        else:
            self.img[m] = colour
        self.label[m] = self.next
        self.line_mask[m] = False          # a region painted over a line hides it
        self.next += 1
        return m

    def line(self, pts, colour=(20, 20, 20), width=3.0, closed=False):
        pts = np.asarray(pts, float)
        if closed:
            pts = np.vstack([pts, pts[:1]])
        t = max(1, int(round(width * SUPERSAMPLE)))
        cv2.polylines(self.img, [self._pts(pts)], False, colour, t, cv2.LINE_8, SHIFT)
        m8 = np.zeros(self.label.shape, np.uint8)
        cv2.polylines(m8, [self._pts(pts)], False, 1, t, cv2.LINE_8, SHIFT)
        self.line_mask |= m8 > 0
        self.lines.append(pts)

    def text(self, text, org, scale, thickness, colour=(20, 20, 20), font=cv2.FONT_HERSHEY_SIMPLEX):
        """Thin text drawn as ink lines; its ideal is the letters' centre lines (skeleton)."""
        from skimage.morphology import skeletonize
        s = SUPERSAMPLE
        m8 = np.zeros(self.label.shape, np.uint8)
        cv2.putText(m8, text, (org[0] * s, org[1] * s), font, scale * s, 1, thickness * s, cv2.LINE_8)
        self.img[m8 > 0] = colour
        self.line_mask |= m8 > 0
        small = np.zeros((H, W), np.uint8)
        cv2.putText(small, text, org, font, scale, 1, thickness, cv2.LINE_8)
        self.extra_ideal |= skeletonize(small > 0)

    def finish(self, name, genre, notes=""):
        s = SUPERSAMPLE
        image = cv2.resize(self.img, (W, H), interpolation=cv2.INTER_AREA)
        label = self.label[::s, ::s]
        clean = self.img[::s, ::s]
        lab = cv2.cvtColor(clean.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
        under_line = self.line_mask[::s, ::s]
        edge = np.zeros(label.shape, bool)
        for dy, dx in ((0, 1), (1, 0)):
            a, b = label[:H - dy, :W - dx], label[dy:, dx:]
            de = np.linalg.norm(lab[:H - dy, :W - dx] - lab[dy:, dx:], axis=2)
            hit = (a != b) & (de >= IDEAL_MIN_DE)
            hit &= ~under_line[:H - dy, :W - dx] & ~under_line[dy:, dx:]
            edge[:H - dy, :W - dx] |= hit
        mask = edge | self.extra_ideal
        lines = list(self.lines)
        for pts in self.lines:
            cv2.polylines(mask.view(np.uint8), [np.round(pts * (1 << SHIFT)).astype(np.int32).reshape(-1, 1, 2)],
                          False, 1, 1, cv2.LINE_8, SHIFT)
        # region outlines as strokes too (the ideal G-code)
        n, comp = cv2.connectedComponents(edge.astype(np.uint8), connectivity=8)
        contours, _ = cv2.findContours(edge.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        lines += [c.reshape(-1, 2).astype(float) for c in contours if len(c) >= 2]
        return Scene(name, genre, image, lines, mask > 0, notes)


# ------------------------------------------------------------------ geometry helpers
def catmull(points, n=24):
    """Smooth curve through `points` (Catmull-Rom)."""
    p = np.asarray(points, float)
    p = np.vstack([p[:1], p, p[-1:]])
    out = []
    for i in range(1, len(p) - 2):
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(p[-2:-1])
    return np.vstack(out)


def ellipse(cx, cy, rx, ry, a0=0.0, a1=360.0, rot=0.0, n=120):
    t = np.radians(np.linspace(a0, a1, n))
    x, y = rx * np.cos(t), ry * np.sin(t)
    r = np.radians(rot)
    return np.c_[cx + x * np.cos(r) - y * np.sin(r), cy + x * np.sin(r) + y * np.cos(r)]


def rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def star(cx, cy, r_out, r_in, k=5, rot=-90.0):
    a = np.radians(rot + np.arange(2 * k) * 180.0 / k)
    r = np.where(np.arange(2 * k) % 2 == 0, r_out, r_in)
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


def shaded_sphere(cx, cy, r, base, light=(-0.5, -0.6, 0.62), ambient=0.25):
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    dx, dy = (xx - cx) / r, (yy - cy) / r
    inside = dx ** 2 + dy ** 2 <= 1.0
    dz = np.sqrt(np.clip(1 - dx ** 2 - dy ** 2, 0, 1))
    lv = np.array(light, np.float32) / np.linalg.norm(light)
    lam = np.clip(dx * lv[0] + dy * lv[1] + dz * lv[2], 0, 1)
    shade = ambient + (1 - ambient) * lam
    img = np.asarray(base, np.float32)[None, None, :] * shade[:, :, None]
    return inside, img


def gradient(c_top, c_bottom, horizontal=False):
    t = np.linspace(0, 1, W if horizontal else H, dtype=np.float32)
    a, b = np.asarray(c_top, np.float32), np.asarray(c_bottom, np.float32)
    ramp = a[None, :] * (1 - t[:, None]) + b[None, :] * t[:, None]
    return np.broadcast_to(ramp[None, :, :] if horizontal else ramp[:, None, :], (H, W, 3)).copy()


# ------------------------------------------------------------------ scenes
def lineart_curves(rng):
    c = Canvas()
    for _ in range(16):
        k = rng.integers(4, 7)
        pts = np.c_[rng.uniform(120, W - 120, k), rng.uniform(100, H - 100, k)]
        pts = pts[np.argsort(pts[:, 0])] if rng.random() < 0.5 else pts[np.argsort(pts[:, 1])]
        c.line(catmull(pts), width=rng.uniform(2.0, 3.5))
    for _ in range(6):
        a = rng.uniform([100, 100], [W - 100, H - 100])
        b = a + rng.uniform(-400, 400, 2)
        c.line(np.clip(np.array([a, b]), 80, [W - 80, H - 80]), width=2.5)
    return c.finish("lineart_curves", "lineart", "random smooth curves and straight lines, 2-3.5 mm ink")


def lineart_house(rng=None):
    c = Canvas()
    w = 3.0
    c.line(rect(520, 420, 1080, 820), width=w, closed=True)                      # walls
    c.line([[480, 440], [800, 200], [1120, 440]], width=w)                         # roof
    c.line(rect(740, 600, 860, 820)[[3, 0, 1, 2]], width=w)                        # door
    c.line(ellipse(840, 715, 8, 8), width=w)                                       # knob
    for x0 in (580, 920):
        c.line(rect(x0, 500, x0 + 110, 600), width=w, closed=True)                 # windows
        c.line([[x0 + 55, 500], [x0 + 55, 600]], width=w)
        c.line([[x0, 550], [x0 + 110, 550]], width=w)
    c.line([[150, 820], [1450, 820]], width=w)                                     # ground
    c.line(ellipse(1320, 190, 70, 70), width=w)                                    # sun
    for a in np.radians(np.arange(0, 360, 30)):
        c.line([[1320 + 95 * np.cos(a), 190 + 95 * np.sin(a)], [1320 + 140 * np.cos(a), 190 + 140 * np.sin(a)]],
               width=w)
    c.line([[300, 820], [300, 640]], width=w)                                      # tree
    c.line([[330, 820], [330, 640]], width=w)
    c.line(catmull([[300, 640], [220, 600], [210, 500], [280, 430], [360, 440], [420, 510], [400, 600], [330, 640]]),
           width=w)
    c.line(catmull([[1180, 840], [1250, 900], [1380, 905], [1470, 860]]), width=w)  # path
    return c.finish("lineart_house", "lineart", "children's-book line drawing, 3 mm ink")


def logo_flat(rng=None):
    c = Canvas()
    navy, red, gold = (110, 45, 20), (40, 40, 200), (40, 180, 230)
    c.region(ellipse(800, 420, 330, 330), navy)
    c.region(ellipse(800, 420, 250, 250), (255, 255, 255))
    c.region(star(800, 420, 220, 90), red)
    band = np.vstack([ellipse(560, 850, 60, 60, 90, 270), ellipse(1040, 850, 60, 60, -90, 90)])
    c.region(band, gold)
    c.region(rect(640, 820, 960, 880), navy)
    return c.finish("logo_flat", "logo", "three-colour badge: ring, star, banner")


def logo_text(rng=None):
    c = Canvas()
    big = np.zeros((H, W), np.uint8)
    cv2.putText(big, "ARTBOT", (170, 560), cv2.FONT_HERSHEY_DUPLEX, 9.0, 1, 34, cv2.LINE_8)
    c.region(big > 0, (30, 30, 30))
    c.region(rect(170, 640, 1430, 690), (60, 60, 200))
    small = np.zeros((H, W), np.uint8)
    cv2.putText(small, "PEN PLOTTER CLUB", (300, 820), cv2.FONT_HERSHEY_SIMPLEX, 2.6, 1, 14, cv2.LINE_8)
    c.region(small > 0, (30, 30, 30))
    return c.finish("logo_text", "text", "bold word mark, red bar, smaller caption")


def architecture(rng=None):
    c = Canvas(bg=(235, 215, 190))
    c.region(np.ones((H, W), bool), gradient((235, 205, 165), (250, 240, 225)))        # sky
    c.region(rect(0, 820, W, H), (120, 125, 130))                                       # street
    left = np.array([[180, 300], [760, 220], [760, 830], [180, 860]], float)            # lit wall
    right = np.array([[760, 220], [1420, 330], [1420, 840], [760, 830]], float)         # shadow wall
    c.region(left, (170, 200, 225))
    c.region(right, (105, 125, 150))
    c.region(np.array([[150, 300], [760, 120], [760, 220], [180, 300]], float), (60, 60, 90))   # roof
    c.region(np.array([[760, 120], [1450, 300], [1420, 330], [760, 220]], float), (40, 40, 70))

    def on_wall(quad, u, v):            # bilinear point on a wall quad, u, v in 0..1
        a, b, cc, d = quad
        return (1 - u) * (1 - v) * a + u * (1 - v) * b + u * v * cc + (1 - u) * v * d

    for quad, colour in ((left, (90, 70, 60)), (right, (60, 45, 40))):
        for i in range(4):
            for j in range(3):
                u0, v0 = 0.08 + i * 0.23, 0.12 + j * 0.25
                if quad is left and i == 1 and j == 2:
                    continue
                win = np.array([on_wall(quad, u0, v0), on_wall(quad, u0 + 0.12, v0),
                                on_wall(quad, u0 + 0.12, v0 + 0.15), on_wall(quad, u0, v0 + 0.15)])
                c.region(win, colour)
    door = np.array([on_wall(left, 0.31, 0.68), on_wall(left, 0.47, 0.68),
                     on_wall(left, 0.47, 1.0), on_wall(left, 0.31, 1.0)])
    c.region(door, (40, 50, 80))
    return c.finish("architecture", "architecture", "two-wall building in perspective, window grid, sky gradient")


def shaded_objects(rng=None):
    c = Canvas()
    c.region(np.ones((H, W), bool), gradient((215, 215, 215), (150, 150, 150)))        # backdrop ramp
    c.region(rect(0, 760, W, H), gradient((120, 120, 120), (90, 90, 90))[:, :, :])     # table
    for cx, cy, r, base in ((380, 560, 200, (60, 90, 220)), (850, 600, 160, (200, 170, 90)),
                            (1250, 520, 240, (120, 200, 120))):
        inside, img = shaded_sphere(cx, cy, r, base)
        c.region(inside, img)
    return c.finish("shaded_objects", "tonal", "three lit spheres on a grey ramp: shading, soft and hard edges")


def tonal_steps(rng=None):
    c = Canvas()
    c.region(rect(80, 80, 1520, 380), gradient((255, 255, 255), (15, 15, 15), horizontal=True))
    for i, g in enumerate((200, 150, 100, 55, 15)):
        c.region(ellipse(240 + i * 280, 680, 120, 120), (g, g, g))
    return c.finish("tonal_steps", "tonal", "white-to-black ramp and five grey discs")


def cartoon_portrait(rng=None):
    c = Canvas(bg=(225, 215, 205))
    c.region(np.ones((H, W), bool), gradient((230, 220, 205), (200, 190, 180)))
    c.region(np.vstack([[400, H], ellipse(800, 1050, 420, 260, 180, 360), [1200, H]]), (90, 50, 30))   # shirt
    c.region(rect(730, 660, 870, 820), (140, 175, 220))                                                   # neck
    c.region(ellipse(800, 330, 250, 270), (40, 45, 60))                                                   # hair
    c.region(ellipse(800, 430, 215, 260), (150, 185, 235))                                                # face
    c.region(ellipse(580, 450, 35, 60), (140, 175, 225))                                                  # ears
    c.region(ellipse(1020, 450, 35, 60), (140, 175, 225))
    for x in (715, 885):
        c.region(ellipse(x, 400, 55, 30), (250, 250, 250))                                                # eyes
        c.region(ellipse(x, 400, 22, 22), (60, 40, 30))
        c.line(catmull([[x - 65, 340], [x, 320], [x + 65, 340]]), colour=(30, 35, 50), width=3)           # brows
    c.line(catmull([[800, 420], [790, 500], [770, 540], [805, 555]]), colour=(70, 100, 150), width=3)    # nose
    c.line(catmull([[720, 600], [760, 625], [840, 625], [880, 600]]), colour=(60, 60, 160), width=3)     # mouth
    return c.finish("cartoon_portrait", "portrait", "flat-shaded cartoon head: hair, eyes, brows, nose, mouth, shirt")


def landscape(rng):
    c = Canvas()
    c.region(np.ones((H, W), bool), gradient((235, 190, 140), (245, 230, 215)))                         # sky
    c.region(ellipse(1250, 230, 90, 90), (150, 230, 250))                                                # sun
    far = np.r_[[[0, 600]], catmull([[0, 520], [250, 380], [480, 470], [760, 330], [1050, 450],
                                        [1300, 360], [1600, 470]], 16), [[W, 600]]]
    c.region(far, (170, 150, 140))
    near = np.r_[[[0, 720]], catmull([[0, 600], [300, 520], [620, 600], [900, 500], [1250, 620],
                                        [1600, 560]], 16), [[W, 720]]]
    c.region(near, (110, 100, 95))
    c.region(rect(0, 700, W, H), (150, 120, 70))                                                         # lake
    for k in range(6):                                                                                   # trees
        x = 120 + k * 95 + rng.uniform(-20, 20)
        c.region(np.array([[x, 560], [x - 45, 700], [x + 45, 700]]), (40, 80, 40))
    for y in (760, 800, 840, 880):                                                                       # ripples
        x = rng.uniform(300, 1200)
        c.line([[x, y], [x + rng.uniform(120, 260), y]], colour=(210, 190, 160), width=2.5)
    return c.finish("landscape", "scene", "sky, sun, two mountain ranges, lake, trees, ripples")


def night_street(rng):
    c = Canvas(bg=(40, 25, 20))
    c.region(np.ones((H, W), bool), gradient((60, 35, 25), (25, 18, 15)))                                # night sky
    c.region(ellipse(1350, 180, 60, 60), (215, 235, 245))                                                # moon
    skyline = [(100, 380, 380), (380, 300, 640), (640, 450, 900), (900, 260, 1150), (1150, 420, 1480)]
    for x0, top, x1 in skyline:
        c.region(rect(x0, top, x1, 900), (35, 30, 30))
        for x in np.arange(x0 + 30, x1 - 50, 70):
            for y in np.arange(top + 40, 860, 90):
                if rng.random() < 0.45:
                    c.region(rect(x, y, x + 35, y + 50), (80, 200, 245))                                 # lit windows
    c.region(rect(0, 900, W, H), (55, 50, 50))
    return c.finish("night_street", "night", "dark skyline with lit windows and a moon (light on dark)")


def patterns(rng=None):
    c = Canvas()
    for i in range(7):                                                                                    # flag
        c.region(rect(80, 80 + i * 50, 700, 130 + i * 50), (40, 40, 190) if i % 2 == 0 else (250, 250, 250))
    c.region(rect(80, 80, 330, 280), (120, 50, 30))
    for i in range(6):                                                                                    # checks
        for j in range(6):
            if (i + j) % 2 == 0:
                c.region(rect(880 + i * 100, 80 + j * 100, 980 + i * 100, 180 + j * 100), (30, 30, 30))
    for i in range(5):                                                                                    # dots
        for j in range(2):
            c.region(ellipse(160 + i * 120, 560 + j * 130, 40, 40), (60, 140, 40))
    c.region(rect(80, 760, 1500, 860), (200, 120, 60))                                                    # band
    return c.finish("patterns", "pattern", "stripes and a canton, a checkerboard, dots, a band")


def silhouettes(rng=None):
    c = Canvas()
    c.region(np.ones((H, W), bool), gradient((90, 110, 240), (170, 210, 250)))                         # sunset
    c.region(np.r_[[[0, H]], catmull([[0, 780], [400, 740], [800, 790], [1200, 730], [1600, 770]], 16), [[W, H]]],
             (25, 25, 30))                                                                                # hill
    c.region(np.array([[300, 760], [380, 420], [460, 760]], float), (25, 25, 30))                        # tree
    c.region(np.array([[260, 600], [380, 300], [500, 600]], float), (25, 25, 30))
    body = np.vstack([ellipse(1000, 560, 40, 45), ])                                                     # person
    c.region(body, (25, 25, 30))
    c.region(np.array([[950, 610], [1050, 610], [1080, 760], [920, 760]], float), (25, 25, 30))
    c.region(ellipse(1300, 700, 70, 40), (25, 25, 30))                                                   # cat body
    c.region(ellipse(1370, 650, 30, 30), (25, 25, 30))                                                   # cat head
    c.region(np.array([[1350, 630], [1355, 600], [1368, 625], [1380, 600], [1390, 630]], float), (25, 25, 30))
    return c.finish("silhouettes", "silhouette", "black cut-outs (trees, a person, a cat) on a sunset sky")


def comic(rng=None):
    c = Canvas(bg=(240, 240, 240))
    c.region(rect(60, 60, 780, 940), (180, 220, 250))                                                    # panel 1
    c.region(ellipse(420, 520, 220, 220), (90, 200, 250))                                                # sun face
    c.region(rect(820, 60, 1540, 940), (230, 200, 160))                                                  # panel 2
    c.region(np.array([[900, 900], [1180, 300], [1460, 900]], float), (60, 160, 90))                     # mountain
    c.region(ellipse(1180, 300, 60, 40, 180, 360), (250, 250, 250))                                      # snow cap
    for pts in (rect(60, 60, 780, 940), rect(820, 60, 1540, 940)):
        c.line(pts, width=3.0, closed=True)
    c.line(ellipse(420, 520, 220, 220), width=3.0)
    c.line(ellipse(350, 470, 20, 30), width=3.0)
    c.line(ellipse(490, 470, 20, 30), width=3.0)
    c.line(catmull([[320, 600], [420, 650], [520, 600]]), width=3.0)
    c.line([[900, 900], [1180, 300], [1460, 900]], width=3.0)
    return c.finish("comic", "comic", "two inked panels with flat colours: a sun face, a mountain")


def small_text(rng=None):
    c = Canvas()
    c.text("Plotters draw with one pen,", (120, 250), 2.4, 3)
    c.text("so every letter is a line.", (120, 400), 2.4, 3)
    c.text("ArtBot 1700 x 1100 mm", (120, 600), 3.2, 4)
    c.region(rect(120, 700, 1480, 712), (40, 40, 40))
    return c.finish("small_text", "text", "captions in a thin stroke font (ideal: letter centre lines)")


SCENES = {
    "lineart_curves": lineart_curves, "lineart_house": lineart_house, "logo_flat": logo_flat,
    "logo_text": logo_text, "architecture": architecture, "shaded_objects": shaded_objects,
    "tonal_steps": tonal_steps, "cartoon_portrait": cartoon_portrait, "landscape": landscape,
    "night_street": night_street, "patterns": patterns, "silhouettes": silhouettes, "comic": comic,
    "small_text": small_text,
}


# ------------------------------------------------------------------ degradations (ideal unchanged)
def noise(img, rng, sigma=12.0):
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def blur(img, rng, sigma=2.0):
    return cv2.GaussianBlur(img, (0, 0), sigma)


def jpeg(img, rng, quality=20):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)


def low_contrast(img, rng):
    return np.clip(128 + 0.4 * (img.astype(np.float32) - 128) + np.array([6, 0, -6]), 0, 255).astype(np.uint8)


def inverted(img, rng):
    return 255 - img


def photo_like(img, rng):
    """Vignette, uneven light, sensor noise and JPEG: a phone photo of the artwork."""
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    light = 0.8 + 0.25 * (xx / W) - 0.15 * ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / (W * W / 4)
    out = img.astype(np.float32) * light[:, :, None]
    return jpeg(noise(np.clip(out, 0, 255).astype(np.uint8), rng, 6.0), rng, 60)


VARIANTS = {
    "lineart_house": ("noise", "blur", "inverted"),
    "logo_flat": ("jpeg", "photo_like"),
    "architecture": ("low_contrast", "noise"),
    "cartoon_portrait": ("blur", "photo_like"),
    "landscape": ("jpeg",),
    "comic": ("photo_like",),
    "small_text": ("blur",),
}
DEGRADE = {"noise": noise, "blur": blur, "jpeg": jpeg, "low_contrast": low_contrast, "inverted": inverted,
           "photo_like": photo_like}


def make(name, seed=7):
    """One scene by name; 'base__variant' names a degraded copy."""
    base, _, variant = name.partition("__")
    rng = np.random.default_rng(seed + sum(map(ord, base)))
    scene = SCENES[base](rng)
    if variant:
        scene.image = DEGRADE[variant](scene.image, np.random.default_rng(seed + sum(map(ord, name))))
        scene.name, scene.notes = name, f"{scene.notes}; {variant.replace('_', ' ')}"
    return scene


def all_names():
    names = list(SCENES)
    for base, variants in VARIANTS.items():
        names += [f"{base}__{v}" for v in variants]
    return names
