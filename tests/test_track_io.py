from motitrack.tracking.track import read_mot, write_mot


def test_mot_roundtrip(tmp_path):
    pred = {0: [(1, 10.0, 20.0, 30.0, 50.0, 0.9, 0)], 1: [], 2: [(2, 5.0, 5.0, 15.0, 25.0, 0.5, 1)]}
    path = tmp_path / "t.txt"
    write_mot(pred, path)
    back = read_mot(path)
    assert back[0] == [(1, 10.0, 20.0, 30.0, 50.0, 0.9, 0)]
    assert 1 not in back and back[2][0][0] == 2
