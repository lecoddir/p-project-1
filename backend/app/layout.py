"""그래프 배치: 이미 놓인 노드는 움직이지 않고, 새 노드만 부모 근처 빈자리에 놓는다.

크기는 프론트엔드(styles.css)의 노드 크기와 맞춰 둔다.
"""
SIZES = {"center": (240, 64), "qa": (220, 76), "file": (200, 52)}
GAP_X, GAP_Y = 32, 56


def _collides(x: float, y: float, kind: str, boxes: list[tuple]) -> bool:
    w, h = SIZES[kind]
    for bx, by, bkind in boxes:
        bw, bh = SIZES[bkind]
        if x < bx + bw + GAP_X and x + w + GAP_X > bx and y < by + bh + GAP_Y / 2 and y + h + GAP_Y / 2 > by:
            return True
    return False


def place_below(parent: tuple, boxes: list[tuple], kind: str = "qa") -> tuple[float, float]:
    """parent=(x, y, 종류). 부모 바로 아래 줄부터 좌우로 번갈아 빈자리를 찾는다."""
    px, py, pkind = parent
    pw, ph = SIZES[pkind]
    w, h = SIZES[kind]
    base_x = px + (pw - w) / 2
    top = py + ph + GAP_Y
    for row in range(8):
        y = top + row * (h + GAP_Y)
        for k in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6):
            x = base_x + k * (w + GAP_X)
            if not _collides(x, y, kind, boxes):
                return x, y
    return base_x, top + 8 * (h + GAP_Y)


def place_beside(anchor: tuple, boxes: list[tuple], kind: str = "file") -> tuple[float, float]:
    """자료 노드는 연결된 문답의 오른쪽에 놓는다."""
    ax, ay, akind = anchor
    aw, _ = SIZES[akind]
    _, h = SIZES[kind]
    for col in range(6):
        x = ax + aw + GAP_X + col * (SIZES[kind][0] + GAP_X)
        for k in (0, 1, -1, 2, -2):
            y = ay + k * (h + GAP_Y / 2 + 4)
            if not _collides(x, y, kind, boxes):
                return x, y
    return ax + aw + GAP_X, ay
