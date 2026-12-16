"""Read-only detectors. The checked source provides the original loss-free validation transformation."""

import cv2
import torch
from torchvision.ops.misc import FrozenBatchNorm2d
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.nms import non_max_suppression

from shared7 import CLS, REPO, V, W, np, read, sha

cv2.setNumThreads(0)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
torch.use_deterministic_algorithms(False)
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(2)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
P = read(REPO / "protocol.json")


def load_model(name, path):
    """The full saved state supplies every parameter, so evaluation needs no COCO download."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["name"] == name
    if name.startswith("YOLO"):
        model = DetectionModel("yolov8n.yaml", ch=3, nc=2, verbose=False)
        # Match the hidden classifier width from COCO transfer (80 channels).
        # A bare two-class constructor uses 64 and cannot restore these weights.
        model.load(DetectionModel("yolov8n.yaml", ch=3, nc=80, verbose=False), verbose=False)
        model.names = dict(enumerate(CLS))
    else:
        backbone = resnet_fpn_backbone(
            backbone_name="resnet50", weights=None, norm_layer=FrozenBatchNorm2d, trainable_layers=3
        )
        model = FasterRCNN(
            backbone,
            num_classes=3,
            min_size=416,
            max_size=416,
            box_score_thresh=0.001,
            box_nms_thresh=0.5,
            box_detections_per_img=100,
        )
        # torchvision's COCO_V1 factory uses eps=0 for frozen batch norm.
        for layer in model.modules():
            if isinstance(layer, FrozenBatchNorm2d):
                layer.eps = 0.0
    model.load_state_dict(state["model"], strict=True)
    assert sum(t.numel() for t in model.parameters()) == state["config"]["identity"]["params"]
    return model.float().eval().to(DEVICE)


def get_model(name):
    manifest = read(V / "gate.json")
    path = W / "weights" / name / "best.pt"
    assert sha(path) == manifest["best"][name]
    return load_model(name, path)


def prepare(img):
    h, w = img.shape[:2]
    k = 416 / max(h, w)
    rw, rh = round(w * k), round(h * k)
    x, y = (416 - rw) // 2, (416 - rh) // 2
    if (w, h) != (rw, rh):
        img = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
    img = cv2.copyMakeBorder(
        img, y, 416 - rh - y, x, 416 - rw - x, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), (x, y, rw / w, rh / h, w, h)


def transfer(t):
    return t[None].to(DEVICE).permute(0, 3, 1, 2).float().div_(255)


def to_common(d):
    return torch.cat([d["boxes"], d["scores"][:, None], d["labels"][:, None] - 1], 1)


def detect(name, net, x):
    if name.startswith("YOLO"):
        raw = net(x)
        return non_max_suppression(
            raw[0] if isinstance(raw, tuple) else raw,
            conf_thres=0.001,
            iou_thres=0.5,
            nc=2,
            max_det=100,
            multi_label=True,
            max_time_img=3.0,
        )[0]
    return to_common(net(list(x))[0])


def restore(det, geom):
    x, y, sx, sy, w, h = geom
    a = det.cpu().numpy().copy()
    assert len(a) <= 100 and np.isfinite(a).all()
    a[:, [0, 2]] = np.clip((a[:, [0, 2]] - x) / sx, 0, w)
    a[:, [1, 3]] = np.clip((a[:, [1, 3]] - y) / sy, 0, h)
    return [
        dict(category_id=int(c), bbox=[x1, y1, x2 - x1, y2 - y1], score=s)
        for x1, y1, x2, y2, s, c in a.tolist()
        if x1 < x2 and y1 < y2
    ]
