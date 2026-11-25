"""Ground-truth tracks (labels_ftid) in pixel xyxy, ready for the TrackEval wrapper."""

from pathlib import Path

from motitrack.data import index_labels, read_labels


def ground_truth(sequence: Path, width: int, height: int, excluded: set[int]):
    labels = index_labels(sequence / "labels_ftid")
    gt, frames = {}, []
    for index in sorted(labels):
        if index in excluded:
            continue
        frames.append(index)
        gt[index] = [(b.track_id, (b.x - b.width / 2) * width, (b.y - b.height / 2) * height,
                      (b.x + b.width / 2) * width, (b.y + b.height / 2) * height)
                     for b in read_labels(labels[index], True)]
    return gt, frames
