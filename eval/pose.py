# Copyright 2026 The PixRenderer Authors.
# SPDX-License-Identifier: Apache-2.0
"""People and their joints in an image, from the DWPose detectors.

Steps around the networks follow the DWPose demo (https://github.com/IDEA-Research/DWPose, Apache-2.0).
"""

from __future__ import annotations

import cv2
import numpy as np

REPOSITORY, PERSON, POSE = "yzd-v/DWPose", "yolox_l.onnx", "dw-ll_ucoco_384.onnx"
JOINTS = [*range(17), 31]  # the 17 body joints of COCO, then the chin
SIDE = 640  # input size of the person detector
MARGIN = 1.25  # space around a person
MEAN, STD = np.array([123.675, 116.28, 103.53]), np.array([58.395, 57.12, 57.375])


def suppress(boxes: np.ndarray, scores: np.ndarray, overlap: float = 0.45) -> np.ndarray:
    """Keep the best of every group of overlapping boxes."""
    left, top, right, bottom = boxes.T
    area = (right - left + 1) * (bottom - top + 1)
    order, keep = scores.argsort()[::-1], []
    while order.size:
        best, order = order[0], order[1:]
        keep.append(best)
        w = np.maximum(0.0, np.minimum(right[best], right[order]) - np.maximum(left[best], left[order]) + 1)
        h = np.maximum(0.0, np.minimum(bottom[best], bottom[order]) - np.maximum(top[best], top[order]) + 1)
        order = order[w * h / (area[best] + area[order] - w * h) <= overlap]
    return boxes[keep]


class PoseDetector:
    def __init__(self, device: int = 0):
        import onnxruntime
        from huggingface_hub import hf_hub_download

        if hasattr(onnxruntime, "preload_dlls"):
            onnxruntime.preload_dlls()
        providers = [("CUDAExecutionProvider", {"device_id": device}), "CPUExecutionProvider"]
        self.person, self.pose = (
            onnxruntime.InferenceSession(hf_hub_download(REPOSITORY, name), providers=providers)
            for name in (PERSON, POSE)
        )
        cells = [np.stack(np.meshgrid(np.arange(n), np.arange(n)), 2).reshape(-1, 2) for n in (80, 40, 20)]
        self.cells = np.concatenate(cells)
        self.stride = np.concatenate([np.full((len(c), 1), s) for c, s in zip(cells, (8, 16, 32), strict=True)])

    def boxes(self, image: np.ndarray) -> np.ndarray:
        """Boxes [N, 4] of the people in a BGR image, as left, top, right, bottom."""
        scale = min(SIDE / image.shape[0], SIDE / image.shape[1])
        h, w = int(image.shape[0] * scale), int(image.shape[1] * scale)
        canvas = np.full((SIDE, SIDE, 3), 114, np.uint8)
        canvas[:h, :w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        found = self._run(self.person, canvas)[0][0]
        centre = (found[:, :2] + self.cells) * self.stride
        half = np.exp(found[:, 2:4]) * self.stride / 2
        score = found[:, 4] * found[:, 5]  # an object, and a person
        boxes = (np.concatenate([centre - half, centre + half], 1) / scale).astype(np.float32)
        return suppress(boxes[score > 0.3], score[score > 0.3])

    def joints(self, image: np.ndarray, box: np.ndarray) -> np.ndarray:
        """The joints [18, 3] of the person in a box of a BGR image, as x, y and confidence."""
        centre = np.array([box[0] + box[2], box[1] + box[3]]) / 2
        width = max(box[2] - box[0], (box[3] - box[1]) * 288 / 384) * MARGIN
        size = np.array([width, width * 384 / 288])
        corners = np.array([[0, 0], [0, -1], [-1, -1]])
        warp = cv2.getAffineTransform(
            np.float32(centre + corners * width / 2), np.float32([144, 192] + corners * 144)
        )
        person = cv2.warpAffine(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), warp, (288, 384), flags=cv2.INTER_LINEAR)
        x, y = (axis[0] for axis in self._run(self.pose, (person - MEAN) / STD))
        points = np.stack([x.argmax(1), y.argmax(1)], 1) / 2 / (288, 384) * size + centre - size / 2
        return np.column_stack([points, np.minimum(x.max(1), y.max(1))])[JOINTS]

    @staticmethod
    def _run(session, image: np.ndarray) -> list[np.ndarray]:
        batch = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
        return session.run(None, {session.get_inputs()[0].name: batch})

    def __call__(self, image: np.ndarray) -> dict:
        """How many people there are, and the box and joints of the largest one."""
        boxes = self.boxes(image)
        if not len(boxes):
            return {"count": 0}
        box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        return {"count": len(boxes), "box": box.tolist(), "joints": self.joints(image, box).tolist()}
