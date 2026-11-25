from motitrack.tracking.trackeval_wrapper import evaluate


def _seq(shift=0, relabel_at=None):
    out = {}
    for f in range(10):
        rows = []
        for tid in (1, 2):
            x = 20 * tid + f
            new = tid + 10 if relabel_at is not None and f >= relabel_at and tid == 1 else tid
            rows.append((new, x + shift, 10, x + 10 + shift, 20))
        out[f] = rows
    return out


def test_perfect_tracker():
    m = evaluate(_seq(), _seq(), list(range(10)))
    assert m["HOTA"] > 0.99 and m["IDF1"] > 0.99 and m["IDSW"] == 0


def test_id_switch_is_counted():
    m = evaluate(_seq(), _seq(relabel_at=5), list(range(10)))
    assert m["IDSW"] == 1 and m["IDF1"] < 1
