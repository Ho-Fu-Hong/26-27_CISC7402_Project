"""Outcome definitions and the training-data covariance reference for the proposal."""
import numpy as np
import torch
from scipy import linalg, ndimage

from src.data import get_subsets, loader
from src.config import MNIST_RGB, OBJECT_DATASETS
from src.models import digit_intensity


def outcomes(dataset):
    if dataset not in ("mnist", *MNIST_RGB):
        return ("classifier_reject", "wrong_class" if dataset in OBJECT_DATASETS else "wrong_digit")
    return ("classifier_reject", "wrong_digit", "fragmented_stroke")


def fragment_area(image):
    """Foreground pixels outside the largest 8-connected component ([-1,1] image)."""
    components, count = ndimage.label(image > 0, structure=np.ones((3, 3)))
    if count < 2:
        return 0
    sizes = np.bincount(components.ravel())[1:]
    return int(sizes.sum() - sizes.max())


@torch.inference_mode()
def reference(judge, diffusion):
    train, validation, _ = get_subsets(diffusion.cfg.dataset)
    strokes = "fragmented_stroke" in outcomes(diffusion.cfg.dataset)
    observations = [[] for _ in range(10)]
    for images, labels in loader(validation, 256, shuffle=False):
        probabilities = judge(images.to(diffusion.device)).softmax(1).cpu()
        intensity = digit_intensity(images) if strokes else images
        for image, digit, probs in zip(intensity[:, 0].numpy(), labels.tolist(), probabilities):
            if int(probs.argmax()) == digit:
                observations[digit].append((float(probs[digit]), fragment_area(image) if strokes else 0))
    confidence, fragments = [], []
    for digit, rows in enumerate(observations):
        if not rows:
            raise ValueError(f"Judge recognized no validation examples of {digit}; inspect judge training.")
        conf, area = np.array(rows).T
        confidence.append(float(np.quantile(conf, 0.05)))
        if strokes:
            fragments.append(max(2, int(np.quantile(area, 0.95, method="higher"))))

    # Center the full training covariance in the generator's input units.
    dim = int(np.prod(diffusion.cfg.image_shape))
    total = np.zeros(dim)
    second = np.zeros((dim, dim))
    for images, _ in loader(train, 512, shuffle=False):
        x = images.flatten(1).numpy().astype(np.float64)
        total += x.sum(axis=0)
        second += x.T @ x
    n = len(train)
    covariance = (second - np.outer(total, total) / n) / (n - 1)
    largest = float(linalg.eigh(covariance, eigvals_only=True, subset_by_index=[dim-1, dim-1])[0])
    product = largest * diffusion.abar.cpu().numpy()[::-1]
    crossings = np.flatnonzero(product >= 1)
    # If the crossing lies outside the simulated schedule there is no in-range prediction.
    step = int(crossings[0] + 1) if len(crossings) and product[0] <= 1 else None
    return dict(confidence_floor=confidence, fragment_area_floor=fragments if strokes else None,
                validation_correct=[len(rows) for rows in observations], train_images=n,
                lambda_max=largest, speciation_reverse_step=step)


@torch.inference_mode()
def measure(judge, images, digits, ref):
    probs = judge(images).softmax(1)
    pred = probs.argmax(1).cpu().numpy()
    p_target = probs.gather(1, digits[:, None]).squeeze(1).cpu().numpy()
    y = digits.cpu().numpy()
    wrong = pred != y
    reject = wrong | (p_target < np.asarray(ref["confidence_floor"])[y])
    if ref["fragment_area_floor"] is None:
        return np.column_stack((reject, wrong)), pred, p_target, None
    area = np.array([fragment_area(img) for img in digit_intensity(images)[:, 0].cpu().numpy()])
    fragmented = ~wrong & (area > np.asarray(ref["fragment_area_floor"])[y])
    return np.column_stack((reject, wrong, fragmented)), pred, p_target, area
