#!/usr/bin/env python
"""
ocular-rigid

Complete pipeline for rigid propagation of Eye_mask.nii labels 1-4:

    Label 1: Right vitreous body central part
    Label 2: Left vitreous body central part
    Label 3: Right anterior chamber
    Label 4: Left anterior chamber

The right eye is modeled with labels (1, 3).
The left eye is modeled with labels (2, 4).

Features
--------
1. Subject-level K-fold cross-validation.
2. Synthetic rigid-motion training pairs generated from meandyn.nii + Eye_mask.nii.
3. Per-fold and aggregate Dice reporting.
4. Independent right-eye and left-eye models.
5. Final model training on all subjects.
6. Inference on every frame of rdynamic.nii.
7. Output 4D segmentation mask preserving label values 1-4.
8. Optional Dice calculation if a real 4D ground-truth mask is available.

Expected folder structure
-------------------------
DATA_ROOT/
    subject_001/
        meandyn.nii or meandyn.nii.gz
        Eye_mask.nii or Eye_mask.nii.gz
        rdynamic.nii or rdynamic.nii.gz
    subject_002/
        ...

Install
-------
    pip install torch nibabel numpy scipy tqdm

Cross-validation + final training
---------------------------------
    python ocular-rigid train-cv ^
        --data-root "D:/Data/Ocular/Ocular segmentation_EyeMask" ^
        --output-dir "./eye_roi_1to4_cv" ^
        --folds 5

Inference with final models
---------------------------
    python ocular-rigid infer ^
        --data-root "D:/Data/Ocular/Ocular segmentation_EyeMask" ^
        --model-dir "./eye_roi_1to4_cv/final_models"

Optional real 4D ground-truth Dice
----------------------------------
Place a 4D mask such as rdynamic_mask.nii.gz in each subject folder and run:

    python ocular-rigid infer ^
        --data-root "D:/Data/Ocular/Ocular segmentation_EyeMask" ^
        --model-dir "./eye_roi_1to4_cv/final_models" ^
        --ground-truth-name "rdynamic_mask"

Important interpretation
------------------------
Cross-validation Dice from this script is computed on held-out subjects, but on
synthetically transformed versions of their meandyn image and mask. It measures
whether the model recovers known simulated rigid motion on unseen subjects.
It is not equivalent to Dice on manually labeled real rdynamic frames.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_dilation
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


RIGHT_LABELS = (1, 3)
LEFT_LABELS = (2, 4)
ALL_LABELS = (1, 2, 3, 4)

DEFAULT_DATA_ROOT = Path(".")

# Empty by default for public use. When no subject IDs are supplied, all valid
# immediate subdirectories under --data-root are discovered automatically.
DEFAULT_SUBJECT_IDS: List[str] = []


# ============================================================================
# Reproducibility
# ============================================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================================
# File discovery and NIfTI I/O
# ============================================================================

def find_nii(folder: Path, stem: str) -> Optional[Path]:
    candidates = [
        folder / f"{stem}.nii",
        folder / f"{stem}.nii.gz",
        folder / f"{stem.lower()}.nii",
        folder / f"{stem.lower()}.nii.gz",
        folder / f"{stem.upper()}.nii",
        folder / f"{stem.upper()}.nii.gz",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    matches = (
        list(folder.glob(f"*{stem}*.nii"))
        + list(folder.glob(f"*{stem}*.nii.gz"))
    )

    return matches[0] if matches else None


@dataclass
class SubjectFiles:
    subject_id: str
    folder: Path
    reference_path: Path
    mask_path: Path
    dynamic_path: Path


def discover_subjects(
    data_root: Path,
    subject_ids: Optional[Sequence[str]] = None,
) -> List[SubjectFiles]:
    """Discover valid subject folders without exposing private identifiers.

    If ``subject_ids`` is provided, only those folders are checked. Otherwise,
    all immediate subdirectories of ``data_root`` are scanned.
    """
    if not data_root.exists():
        raise FileNotFoundError(f"Data root does not exist: {data_root}")

    if subject_ids:
        candidate_ids = list(subject_ids)
    else:
        candidate_ids = sorted(
            path.name for path in data_root.iterdir() if path.is_dir()
        )

    subjects: List[SubjectFiles] = []
    skipped: List[str] = []

    for subject_id in candidate_ids:
        folder = data_root / subject_id
        reference = find_nii(folder, "meandyn")
        mask = find_nii(folder, "Eye_mask")
        dynamic = find_nii(folder, "rdynamic")

        if reference is None or mask is None or dynamic is None:
            skipped.append(subject_id)
            continue

        subjects.append(
            SubjectFiles(
                subject_id=subject_id,
                folder=folder,
                reference_path=reference,
                mask_path=mask,
                dynamic_path=dynamic,
            )
        )

    if skipped:
        print(
            "Skipped folders missing meandyn, Eye_mask, or rdynamic: "
            + ", ".join(skipped)
        )

    if not subjects:
        raise FileNotFoundError(
            "No valid subject folders found under the data root."
        )

    return subjects


def load_nifti(path: Path) -> Tuple[np.ndarray, nib.Nifti1Image]:
    nii = nib.load(str(path))
    data = np.asarray(nii.dataobj, dtype=np.float32)
    data = np.nan_to_num(
        data,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    return data, nii


# ============================================================================
# ROI handling and preprocessing
# ============================================================================

def select_binary_mask(
    mask: np.ndarray,
    labels: Sequence[int],
) -> np.ndarray:
    rounded = np.rint(mask).astype(np.int16)
    return np.isin(
        rounded,
        np.asarray(labels, dtype=np.int16),
    ).astype(np.float32)


def select_multiclass_mask(
    mask: np.ndarray,
    labels: Sequence[int] = ALL_LABELS,
) -> np.ndarray:
    rounded = np.rint(mask).astype(np.int16)
    output = np.zeros(mask.shape, dtype=np.uint8)

    for label in labels:
        output[rounded == label] = np.uint8(label)

    return output


def bbox_from_mask(
    mask: np.ndarray,
    margin: int,
) -> Tuple[slice, slice, slice]:
    coordinates = np.argwhere(mask > 0)

    if coordinates.size == 0:
        raise ValueError("Selected labels are absent from Eye_mask.nii.")

    low = np.maximum(
        coordinates.min(axis=0) - margin,
        0,
    )
    high = np.minimum(
        coordinates.max(axis=0) + margin + 1,
        np.asarray(mask.shape),
    )

    return tuple(
        slice(int(start), int(stop))
        for start, stop in zip(low, high)
    )  # type: ignore[return-value]


def pad_or_crop_3d(
    array: np.ndarray,
    target_shape: Sequence[int],
) -> np.ndarray:
    if array.ndim != 3:
        raise ValueError(
            f"pad_or_crop_3d expects 3D input, got shape {array.shape}."
        )

    crop_slices = []

    for current, target in zip(array.shape, target_shape):
        if current > target:
            start = (current - target) // 2
            crop_slices.append(
                slice(start, start + target)
            )
        else:
            crop_slices.append(slice(0, current))

    result = array[tuple(crop_slices)]

    padding = []

    for current, target in zip(result.shape, target_shape):
        difference = max(target - current, 0)
        before = difference // 2
        after = difference - before
        padding.append((before, after))

    return np.pad(
        result,
        padding,
        mode="constant",
    )


def robust_normalize(
    image: np.ndarray,
    eye_mask: np.ndarray,
) -> np.ndarray:
    support = binary_dilation(
        eye_mask > 0,
        iterations=5,
    )
    values = image[support]

    if values.size < 10:
        values = image[np.isfinite(image)]

    lower, upper = np.percentile(
        values,
        [1.0, 99.0],
    )

    clipped = np.clip(
        image,
        lower,
        upper,
    )

    support_values = clipped[support]
    mean = float(support_values.mean())
    standard_deviation = float(support_values.std())

    if standard_deviation < 1e-6:
        standard_deviation = 1.0

    return (
        (clipped - mean)
        / standard_deviation
    ).astype(np.float32)


# ============================================================================
# Rigid transform utilities
# ============================================================================

def euler_to_theta(
    rotation: torch.Tensor,
    translation: torch.Tensor,
) -> torch.Tensor:
    """
    Args:
        rotation:
            [B, 3] containing rx, ry, rz in radians.
        translation:
            [B, 3] containing normalized x, y, z translation.

    Returns:
        [B, 3, 4] affine matrices for affine_grid.
    """
    rx, ry, rz = rotation.unbind(dim=1)
    tx, ty, tz = translation.unbind(dim=1)

    ones = torch.ones_like(rx)
    zeros = torch.zeros_like(rx)

    cosine_x, sine_x = torch.cos(rx), torch.sin(rx)
    cosine_y, sine_y = torch.cos(ry), torch.sin(ry)
    cosine_z, sine_z = torch.cos(rz), torch.sin(rz)

    rotation_x = torch.stack(
        [
            ones, zeros, zeros,
            zeros, cosine_x, -sine_x,
            zeros, sine_x, cosine_x,
        ],
        dim=1,
    ).reshape(-1, 3, 3)

    rotation_y = torch.stack(
        [
            cosine_y, zeros, sine_y,
            zeros, ones, zeros,
            -sine_y, zeros, cosine_y,
        ],
        dim=1,
    ).reshape(-1, 3, 3)

    rotation_z = torch.stack(
        [
            cosine_z, -sine_z, zeros,
            sine_z, cosine_z, zeros,
            zeros, zeros, ones,
        ],
        dim=1,
    ).reshape(-1, 3, 3)

    rotation_matrix = (
        rotation_z
        @ rotation_y
        @ rotation_x
    )

    translation_vector = torch.stack(
        [tx, ty, tz],
        dim=1,
    ).unsqueeze(-1)

    return torch.cat(
        [rotation_matrix, translation_vector],
        dim=2,
    )


def warp_volume(
    volume: torch.Tensor,
    theta: torch.Tensor,
    mode: str,
    padding_mode: str,
) -> torch.Tensor:
    grid = F.affine_grid(
        theta,
        size=volume.shape,
        align_corners=False,
    )

    return F.grid_sample(
        volume,
        grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=False,
    )


# ============================================================================
# Neural network
# ============================================================================

class ConvBlock3D(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
    ) -> None:
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv3d(
                input_channels,
                output_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.InstanceNorm3d(output_channels),
            nn.LeakyReLU(0.1, inplace=True),

            nn.Conv3d(
                output_channels,
                output_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.InstanceNorm3d(output_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(
        self,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        return self.layers(tensor)


class RigidRegistrationNet(nn.Module):
    def __init__(
        self,
        maximum_rotation_degrees: float,
        maximum_translation_normalized: float,
    ) -> None:
        super().__init__()

        self.maximum_rotation = math.radians(
            maximum_rotation_degrees
        )
        self.maximum_translation = (
            maximum_translation_normalized
        )

        # Keep a 4x4x4 spatial feature map. Global pooling to 1x1x1
        # removes most position information and makes rigid-motion regression
        # unnecessarily difficult.
        self.encoder = nn.Sequential(
            ConvBlock3D(2, 16),
            nn.MaxPool3d(2),

            ConvBlock3D(16, 32),
            nn.MaxPool3d(2),

            ConvBlock3D(32, 64),
            nn.MaxPool3d(2),

            ConvBlock3D(64, 128),
            nn.AdaptiveAvgPool3d((4, 4, 4)),
        )

        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4 * 4, 256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(64, 6),
        )

        # Initialize as identity.
        nn.init.zeros_(
            self.regressor[-1].weight
        )
        nn.init.zeros_(
            self.regressor[-1].bias
        )

    def forward(
        self,
        reference: torch.Tensor,
        moving: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        combined = torch.cat(
            [reference, moving],
            dim=1,
        )

        features = self.encoder(combined)
        raw_parameters = self.regressor(features)

        rotation = (
            torch.tanh(raw_parameters[:, :3])
            * self.maximum_rotation
        )

        translation = (
            torch.tanh(raw_parameters[:, 3:])
            * self.maximum_translation
        )

        parameters = torch.cat(
            [rotation, translation],
            dim=1,
        )

        theta = euler_to_theta(
            rotation,
            translation,
        )

        return theta, parameters


# ============================================================================
# Synthetic dataset
# ============================================================================

class SyntheticRigidEyeDataset(Dataset):
    def __init__(
        self,
        subjects: Sequence[SubjectFiles],
        labels: Sequence[int],
        roi_shape: Sequence[int],
        margin: int,
        samples_per_subject: int,
        maximum_rotation_degrees: float,
        maximum_translation_voxels: float,
        deterministic: bool,
        base_seed: int,
    ) -> None:
        self.subjects = list(subjects)
        self.labels = tuple(labels)
        self.roi_shape = tuple(
            int(value)
            for value in roi_shape
        )
        self.margin = int(margin)
        self.samples_per_subject = int(
            samples_per_subject
        )
        self.maximum_rotation_radians = math.radians(
            maximum_rotation_degrees
        )
        self.maximum_translation_voxels = float(
            maximum_translation_voxels
        )
        self.deterministic = bool(deterministic)
        self.base_seed = int(base_seed)

        self.cache: Dict[
            str,
            Tuple[np.ndarray, np.ndarray],
        ] = {}

    def __len__(self) -> int:
        return (
            len(self.subjects)
            * self.samples_per_subject
        )

    def _load_subject(
        self,
        subject: SubjectFiles,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if subject.subject_id in self.cache:
            return self.cache[subject.subject_id]

        reference, _ = load_nifti(
            subject.reference_path
        )
        raw_mask, _ = load_nifti(
            subject.mask_path
        )

        if reference.ndim != 3:
            raise ValueError(
                f"{subject.subject_id}: meandyn must be 3D."
            )

        if raw_mask.ndim != 3:
            raise ValueError(
                f"{subject.subject_id}: Eye_mask must be 3D."
            )

        if reference.shape != raw_mask.shape:
            raise ValueError(
                f"{subject.subject_id}: shape mismatch: "
                f"meandyn={reference.shape}, "
                f"Eye_mask={raw_mask.shape}."
            )

        binary_mask = select_binary_mask(
            raw_mask,
            self.labels,
        )

        region = bbox_from_mask(
            binary_mask,
            self.margin,
        )

        reference_crop = pad_or_crop_3d(
            reference[region],
            self.roi_shape,
        )
        mask_crop = pad_or_crop_3d(
            binary_mask[region],
            self.roi_shape,
        )

        reference_crop = robust_normalize(
            reference_crop,
            mask_crop,
        )

        self.cache[subject.subject_id] = (
            reference_crop,
            mask_crop,
        )

        return reference_crop, mask_crop

    def _generator_for_index(
        self,
        index: int,
    ) -> Optional[torch.Generator]:
        if not self.deterministic:
            return None

        generator = torch.Generator()
        generator.manual_seed(
            self.base_seed + index
        )
        return generator

    def __getitem__(
        self,
        index: int,
    ) -> Dict[str, torch.Tensor]:
        subject_index = (
            index // self.samples_per_subject
        )
        subject = self.subjects[subject_index]

        reference_array, mask_array = (
            self._load_subject(subject)
        )

        reference = torch.from_numpy(
            reference_array
        )[None].float()

        reference_mask = torch.from_numpy(
            mask_array
        )[None].float()

        generator = self._generator_for_index(
            index
        )

        rotation = (
            torch.rand(
                3,
                generator=generator,
            )
            * 2.0
            - 1.0
        ) * self.maximum_rotation_radians

        depth, height, width = self.roi_shape

        maximum_translation_normalized = torch.tensor(
            [
                2.0
                * self.maximum_translation_voxels
                / width,
                2.0
                * self.maximum_translation_voxels
                / height,
                2.0
                * self.maximum_translation_voxels
                / depth,
            ],
            dtype=torch.float32,
        )

        translation = (
            torch.rand(
                3,
                generator=generator,
            )
            * 2.0
            - 1.0
        ) * maximum_translation_normalized

        theta = euler_to_theta(
            rotation[None],
            translation[None],
        )[0]

        moving = warp_volume(
            reference[None],
            theta[None],
            mode="bilinear",
            padding_mode="border",
        )[0]

        moving_mask = warp_volume(
            reference_mask[None],
            theta[None],
            mode="nearest",
            padding_mode="zeros",
        )[0]

        scale = (
            torch.rand(
                1,
                generator=generator,
            )
            * 0.30
            + 0.85
        ).item()

        offset = (
            torch.rand(
                1,
                generator=generator,
            )
            * 0.30
            - 0.15
        ).item()

        noise_standard_deviation = (
            torch.rand(
                1,
                generator=generator,
            )
            * 0.05
        ).item()

        noise = torch.randn(
            moving.shape,
            generator=generator,
            dtype=moving.dtype,
        )

        moving = (
            moving * scale
            + offset
            + noise
            * noise_standard_deviation
        )

        return {
            "reference": reference,
            "moving": moving,
            "reference_mask": reference_mask,
            "moving_mask": moving_mask,
            "rotation": rotation.float(),
            "translation": translation.float(),
        }


# ============================================================================
# Losses and metrics
# ============================================================================

def soft_dice_score(
    prediction: torch.Tensor,
    target: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    dimensions = tuple(
        range(1, prediction.ndim)
    )

    intersection = torch.sum(
        prediction * target,
        dim=dimensions,
    )

    denominator = (
        torch.sum(prediction, dim=dimensions)
        + torch.sum(target, dim=dimensions)
    )

    return (
        (2.0 * intersection + epsilon)
        / (denominator + epsilon)
    ).mean()


def hard_dice_score(
    prediction: torch.Tensor,
    target: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    prediction_binary = (
        prediction > 0.5
    ).float()
    target_binary = (
        target > 0.5
    ).float()

    return soft_dice_score(
        prediction_binary,
        target_binary,
        epsilon,
    )


def global_ncc_loss(
    first: torch.Tensor,
    second: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    first_centered = (
        first
        - first.mean(
            dim=(2, 3, 4),
            keepdim=True,
        )
    )

    second_centered = (
        second
        - second.mean(
            dim=(2, 3, 4),
            keepdim=True,
        )
    )

    numerator = torch.sum(
        first_centered * second_centered,
        dim=(2, 3, 4),
    )

    denominator = torch.sqrt(
        torch.sum(
            first_centered.square(),
            dim=(2, 3, 4),
        )
        * torch.sum(
            second_centered.square(),
            dim=(2, 3, 4),
        )
        + epsilon
    )

    return -(
        numerator / denominator
    ).mean()


def compute_loss_and_metrics(
    model: RigidRegistrationNet,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    reference = batch["reference"].to(
        device,
        non_blocking=True,
    )
    moving = batch["moving"].to(
        device,
        non_blocking=True,
    )
    reference_mask = batch[
        "reference_mask"
    ].to(
        device,
        non_blocking=True,
    )
    moving_mask = batch[
        "moving_mask"
    ].to(
        device,
        non_blocking=True,
    )
    true_rotation = batch[
        "rotation"
    ].to(
        device,
        non_blocking=True,
    )
    true_translation = batch[
        "translation"
    ].to(
        device,
        non_blocking=True,
    )

    theta, parameters = model(
        reference,
        moving,
    )

    predicted_rotation = parameters[:, :3]
    predicted_translation = parameters[:, 3:]

    warped_reference = warp_volume(
        reference,
        theta,
        mode="bilinear",
        padding_mode="border",
    )

    warped_mask_soft = warp_volume(
        reference_mask,
        theta,
        mode="bilinear",
        padding_mode="zeros",
    )

    # Normalize parameter errors to comparable dimensionless ranges.
    # Without normalization, the small numerical scale of radians and
    # affine-grid translation can produce weak gradients.
    maximum_rotation = max(
        float(model.maximum_rotation),
        1e-6,
    )
    maximum_translation = max(
        float(model.maximum_translation),
        1e-6,
    )

    rotation_loss = F.mse_loss(
        predicted_rotation / maximum_rotation,
        true_rotation / maximum_rotation,
    )

    translation_loss = F.mse_loss(
        predicted_translation / maximum_translation,
        true_translation / maximum_translation,
    )

    dice_loss = (
        1.0
        - soft_dice_score(
            warped_mask_soft,
            moving_mask,
        )
    )

    image_loss = global_ncc_loss(
        warped_reference,
        moving,
    )

    total_loss = (
        1.0 * rotation_loss
        + 1.0 * translation_loss
        + 2.0 * dice_loss
        + 0.05 * image_loss
    )

    hard_dice = hard_dice_score(
        warped_mask_soft,
        moving_mask,
    )

    metrics = {
        "loss": float(
            total_loss.detach().cpu()
        ),
        "soft_dice": float(
            (1.0 - dice_loss).detach().cpu()
        ),
        "hard_dice": float(
            hard_dice.detach().cpu()
        ),
        "rotation_mse": float(
            rotation_loss.detach().cpu()
        ),
        "translation_mse": float(
            translation_loss.detach().cpu()
        ),
        "ncc_loss": float(
            image_loss.detach().cpu()
        ),
    }

    return total_loss, metrics


# ============================================================================
# Data splitting
# ============================================================================

def make_kfold_splits(
    subjects: Sequence[SubjectFiles],
    number_of_folds: int,
    seed: int,
) -> List[
    Tuple[
        List[SubjectFiles],
        List[SubjectFiles],
    ]
]:
    subjects = list(subjects)

    if number_of_folds < 2:
        raise ValueError(
            "number_of_folds must be at least 2."
        )

    if number_of_folds > len(subjects):
        raise ValueError(
            f"Requested {number_of_folds} folds for only "
            f"{len(subjects)} subjects."
        )

    shuffled = subjects.copy()
    random.Random(seed).shuffle(shuffled)

    fold_sizes = [
        len(shuffled) // number_of_folds
        for _ in range(number_of_folds)
    ]

    for index in range(
        len(shuffled) % number_of_folds
    ):
        fold_sizes[index] += 1

    folds: List[List[SubjectFiles]] = []
    start = 0

    for fold_size in fold_sizes:
        stop = start + fold_size
        folds.append(
            shuffled[start:stop]
        )
        start = stop

    splits = []

    for fold_index in range(number_of_folds):
        validation_subjects = folds[fold_index]

        training_subjects = [
            subject
            for index, fold in enumerate(folds)
            if index != fold_index
            for subject in fold
        ]

        splits.append(
            (
                training_subjects,
                validation_subjects,
            )
        )

    return splits


# ============================================================================
# Training helpers
# ============================================================================

def run_epoch(
    model: RigidRegistrationNet,
    loader: DataLoader,
    device: torch.device,
    optimizer: Optional[
        torch.optim.Optimizer
    ],
) -> Dict[str, float]:
    is_training = optimizer is not None
    model.train(is_training)

    totals: Dict[str, float] = {}
    total_samples = 0

    context = (
        torch.enable_grad()
        if is_training
        else torch.no_grad()
    )

    with context:
        for batch in tqdm(
            loader,
            leave=False,
        ):
            if is_training:
                optimizer.zero_grad(
                    set_to_none=True
                )

            loss, metrics = (
                compute_loss_and_metrics(
                    model,
                    batch,
                    device,
                )
            )

            if is_training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                )

                optimizer.step()

            batch_size = batch[
                "reference"
            ].shape[0]

            total_samples += batch_size

            for key, value in metrics.items():
                totals[key] = (
                    totals.get(key, 0.0)
                    + value * batch_size
                )

    return {
        key: value / max(
            total_samples,
            1,
        )
        for key, value in totals.items()
    }


def build_model(
    roi_shape: Sequence[int],
    maximum_rotation_degrees: float,
    maximum_translation_voxels: float,
    device: torch.device,
) -> RigidRegistrationNet:
    maximum_translation_normalized = (
        2.0
        * maximum_translation_voxels
        / min(roi_shape)
    )

    return RigidRegistrationNet(
        maximum_rotation_degrees=(
            maximum_rotation_degrees
        ),
        maximum_translation_normalized=(
            maximum_translation_normalized
        ),
    ).to(device)


def create_loaders(
    training_subjects: Sequence[SubjectFiles],
    validation_subjects: Sequence[SubjectFiles],
    labels: Sequence[int],
    args: argparse.Namespace,
    fold_seed: int,
) -> Tuple[DataLoader, DataLoader]:
    training_dataset = (
        SyntheticRigidEyeDataset(
            subjects=training_subjects,
            labels=labels,
            roi_shape=args.roi_shape,
            margin=args.margin,
            samples_per_subject=(
                args.samples_per_subject
            ),
            maximum_rotation_degrees=(
                args.max_rotation_degrees
            ),
            maximum_translation_voxels=(
                args.max_translation_voxels
            ),
            deterministic=False,
            base_seed=fold_seed,
        )
    )

    validation_dataset = (
        SyntheticRigidEyeDataset(
            subjects=validation_subjects,
            labels=labels,
            roi_shape=args.roi_shape,
            margin=args.margin,
            samples_per_subject=(
                args.validation_samples_per_subject
            ),
            maximum_rotation_degrees=(
                args.max_rotation_degrees
            ),
            maximum_translation_voxels=(
                args.max_translation_voxels
            ),
            deterministic=True,
            base_seed=fold_seed + 100000,
        )
    )

    training_loader = DataLoader(
        training_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    return (
        training_loader,
        validation_loader,
    )


def train_one_fold_one_eye(
    eye_name: str,
    labels: Sequence[int],
    fold_index: int,
    training_subjects: Sequence[SubjectFiles],
    validation_subjects: Sequence[SubjectFiles],
    fold_directory: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, object]:
    print(
        f"\nFold {fold_index + 1}/{args.folds} "
        f"| {eye_name} eye "
        f"| labels {tuple(labels)}"
    )

    fold_seed = (
        args.seed
        + fold_index * 1000
        + (0 if eye_name == "right" else 500)
    )

    set_seed(fold_seed)

    training_loader, validation_loader = (
        create_loaders(
            training_subjects=training_subjects,
            validation_subjects=validation_subjects,
            labels=labels,
            args=args,
            fold_seed=fold_seed,
        )
    )

    model = build_model(
        roi_shape=args.roi_shape,
        maximum_rotation_degrees=(
            args.max_rotation_degrees
        ),
        maximum_translation_voxels=(
            args.max_translation_voxels
        ),
        device=device,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=5,
        )
    )

    eye_directory = (
        fold_directory / eye_name
    )
    eye_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_hard_dice = -1.0
    best_metrics: Dict[str, float] = {}
    best_epoch = 0
    history: List[Dict[str, object]] = []

    for epoch in range(
        1,
        args.epochs + 1,
    ):
        training_metrics = run_epoch(
            model,
            training_loader,
            device,
            optimizer,
        )

        validation_metrics = run_epoch(
            model,
            validation_loader,
            device,
            None,
        )

        scheduler.step(
            validation_metrics["hard_dice"]
        )

        history_row = {
            "epoch": epoch,
            "train": training_metrics,
            "validation": validation_metrics,
        }
        history.append(history_row)

        print(
            f"{eye_name} "
            f"epoch {epoch:03d} | "
            f"train hard Dice="
            f"{training_metrics['hard_dice']:.4f} | "
            f"val hard Dice="
            f"{validation_metrics['hard_dice']:.4f}"
        )

        checkpoint = {
            "model_state": (
                model.state_dict()
            ),
            "eye_name": eye_name,
            "labels": list(labels),
            "fold_index": fold_index,
            "roi_shape": list(
                args.roi_shape
            ),
            "margin": args.margin,
            "max_rotation_degrees": (
                args.max_rotation_degrees
            ),
            "max_translation_voxels": (
                args.max_translation_voxels
            ),
            "epoch": epoch,
            "training_subjects": [
                subject.subject_id
                for subject in training_subjects
            ],
            "validation_subjects": [
                subject.subject_id
                for subject in validation_subjects
            ],
            "validation_metrics": (
                validation_metrics
            ),
        }

        torch.save(
            checkpoint,
            eye_directory / "last.pt",
        )

        if (
            validation_metrics["hard_dice"]
            > best_hard_dice
        ):
            best_hard_dice = (
                validation_metrics["hard_dice"]
            )
            best_metrics = (
                validation_metrics.copy()
            )
            best_epoch = epoch

            torch.save(
                checkpoint,
                eye_directory / "best.pt",
            )

        with open(
            eye_directory / "history.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                history,
                file,
                indent=2,
            )

    result: Dict[str, object] = {
        "fold": fold_index + 1,
        "eye": eye_name,
        "labels": list(labels),
        "best_epoch": best_epoch,
        "training_subjects": [
            subject.subject_id
            for subject in training_subjects
        ],
        "validation_subjects": [
            subject.subject_id
            for subject in validation_subjects
        ],
        **best_metrics,
    }

    return result


def save_cv_results(
    results: Sequence[Dict[str, object]],
    output_directory: Path,
) -> None:
    csv_path = (
        output_directory
        / "cross_validation_results.csv"
    )

    fieldnames = [
        "fold",
        "eye",
        "labels",
        "best_epoch",
        "loss",
        "soft_dice",
        "hard_dice",
        "rotation_mse",
        "translation_mse",
        "ncc_loss",
        "training_subjects",
        "validation_subjects",
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        for result in results:
            row = {
                key: result.get(key, "")
                for key in fieldnames
            }

            row["labels"] = json.dumps(
                row["labels"]
            )
            row["training_subjects"] = (
                json.dumps(
                    row["training_subjects"]
                )
            )
            row["validation_subjects"] = (
                json.dumps(
                    row["validation_subjects"]
                )
            )

            writer.writerow(row)

    summary: Dict[str, Dict[str, float]] = {}

    for eye_name in ("right", "left"):
        eye_results = [
            result
            for result in results
            if result["eye"] == eye_name
        ]

        hard_dice_values = np.asarray(
            [
                float(result["hard_dice"])
                for result in eye_results
            ],
            dtype=np.float64,
        )

        soft_dice_values = np.asarray(
            [
                float(result["soft_dice"])
                for result in eye_results
            ],
            dtype=np.float64,
        )

        summary[eye_name] = {
            "number_of_folds": float(
                len(eye_results)
            ),
            "mean_hard_dice": float(
                hard_dice_values.mean()
            ),
            "std_hard_dice": float(
                hard_dice_values.std(
                    ddof=1
                )
                if len(hard_dice_values) > 1
                else 0.0
            ),
            "mean_soft_dice": float(
                soft_dice_values.mean()
            ),
            "std_soft_dice": float(
                soft_dice_values.std(
                    ddof=1
                )
                if len(soft_dice_values) > 1
                else 0.0
            ),
        }

    all_hard_dice = np.asarray(
        [
            float(result["hard_dice"])
            for result in results
        ],
        dtype=np.float64,
    )

    summary["combined_fold_eye_average"] = {
        "mean_hard_dice": float(
            all_hard_dice.mean()
        ),
        "std_hard_dice": float(
            all_hard_dice.std(ddof=1)
            if len(all_hard_dice) > 1
            else 0.0
        ),
    }

    with open(
        output_directory
        / "cross_validation_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
        )

    print("\nCross-validation summary")
    print(
        "Right eye hard Dice: "
        f"{summary['right']['mean_hard_dice']:.4f} "
        f"± {summary['right']['std_hard_dice']:.4f}"
    )
    print(
        "Left eye hard Dice: "
        f"{summary['left']['mean_hard_dice']:.4f} "
        f"± {summary['left']['std_hard_dice']:.4f}"
    )


def train_final_model_one_eye(
    eye_name: str,
    labels: Sequence[int],
    subjects: Sequence[SubjectFiles],
    output_directory: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    print(
        f"\nTraining final {eye_name} model "
        f"on all {len(subjects)} subjects."
    )

    final_seed = (
        args.seed
        + (20000 if eye_name == "right" else 30000)
    )
    set_seed(final_seed)

    dataset = SyntheticRigidEyeDataset(
        subjects=subjects,
        labels=labels,
        roi_shape=args.roi_shape,
        margin=args.margin,
        samples_per_subject=(
            args.samples_per_subject
        ),
        maximum_rotation_degrees=(
            args.max_rotation_degrees
        ),
        maximum_translation_voxels=(
            args.max_translation_voxels
        ),
        deterministic=False,
        base_seed=final_seed,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = build_model(
        roi_shape=args.roi_shape,
        maximum_rotation_degrees=(
            args.max_rotation_degrees
        ),
        maximum_translation_voxels=(
            args.max_translation_voxels
        ),
        device=device,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    history = []

    for epoch in range(
        1,
        args.final_epochs + 1,
    ):
        metrics = run_epoch(
            model,
            loader,
            device,
            optimizer,
        )

        history.append(
            {
                "epoch": epoch,
                "training": metrics,
            }
        )

        print(
            f"final {eye_name} "
            f"epoch {epoch:03d} | "
            f"hard Dice="
            f"{metrics['hard_dice']:.4f}"
        )

    eye_directory = (
        output_directory / eye_name
    )
    eye_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "model_state": model.state_dict(),
        "eye_name": eye_name,
        "labels": list(labels),
        "roi_shape": list(args.roi_shape),
        "margin": args.margin,
        "max_rotation_degrees": (
            args.max_rotation_degrees
        ),
        "max_translation_voxels": (
            args.max_translation_voxels
        ),
        "subjects": [
            subject.subject_id
            for subject in subjects
        ],
        "epochs": args.final_epochs,
    }

    torch.save(
        checkpoint,
        eye_directory / "best.pt",
    )

    with open(
        eye_directory / "history.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            history,
            file,
            indent=2,
        )


def train_cv_command(
    args: argparse.Namespace,
) -> None:
    set_seed(args.seed)

    output_directory = Path(
        args.output_dir
    )
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    subjects = discover_subjects(
        Path(args.data_root),
        subject_ids=args.subject_ids,
    )

    print(
        f"Found {len(subjects)} subjects."
    )

    splits = make_kfold_splits(
        subjects=subjects,
        number_of_folds=args.folds,
        seed=args.seed,
    )

    device = torch.device(
        args.device
        if args.device
        else (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    )

    configuration = {
        key: value
        for key, value in vars(args).items()
        if key != "function"
    }
    configuration["subjects"] = [
        subject.subject_id
        for subject in subjects
    ]

    with open(
        output_directory / "config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            configuration,
            file,
            indent=2,
        )

    all_results: List[
        Dict[str, object]
    ] = []

    for fold_index, (
        training_subjects,
        validation_subjects,
    ) in enumerate(splits):
        fold_directory = (
            output_directory
            / f"fold_{fold_index + 1}"
        )
        fold_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        split_information = {
            "fold": fold_index + 1,
            "training_subjects": [
                subject.subject_id
                for subject in training_subjects
            ],
            "validation_subjects": [
                subject.subject_id
                for subject in validation_subjects
            ],
        }

        with open(
            fold_directory / "split.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                split_information,
                file,
                indent=2,
            )

        right_result = train_one_fold_one_eye(
            eye_name="right",
            labels=RIGHT_LABELS,
            fold_index=fold_index,
            training_subjects=(
                training_subjects
            ),
            validation_subjects=(
                validation_subjects
            ),
            fold_directory=fold_directory,
            args=args,
            device=device,
        )

        left_result = train_one_fold_one_eye(
            eye_name="left",
            labels=LEFT_LABELS,
            fold_index=fold_index,
            training_subjects=(
                training_subjects
            ),
            validation_subjects=(
                validation_subjects
            ),
            fold_directory=fold_directory,
            args=args,
            device=device,
        )

        all_results.extend(
            [right_result, left_result]
        )

    save_cv_results(
        all_results,
        output_directory,
    )

    if not args.skip_final_training:
        final_model_directory = (
            output_directory
            / "final_models"
        )

        train_final_model_one_eye(
            eye_name="right",
            labels=RIGHT_LABELS,
            subjects=subjects,
            output_directory=(
                final_model_directory
            ),
            args=args,
            device=device,
        )

        train_final_model_one_eye(
            eye_name="left",
            labels=LEFT_LABELS,
            subjects=subjects,
            output_directory=(
                final_model_directory
            ),
            args=args,
            device=device,
        )


# ============================================================================
# Inference
# ============================================================================

def load_trained_model(
    checkpoint_path: Path,
    device: torch.device,
) -> Tuple[
    RigidRegistrationNet,
    Dict[str, object],
]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    roi_shape = checkpoint[
        "roi_shape"
    ]

    model = build_model(
        roi_shape=roi_shape,
        maximum_rotation_degrees=float(
            checkpoint[
                "max_rotation_degrees"
            ]
        ),
        maximum_translation_voxels=float(
            checkpoint[
                "max_translation_voxels"
            ]
        ),
        device=device,
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )
    model.eval()

    return model, checkpoint


@torch.no_grad()
def infer_one_eye(
    reference: np.ndarray,
    dynamic: np.ndarray,
    multiclass_reference_mask: np.ndarray,
    labels: Sequence[int],
    model: RigidRegistrationNet,
    checkpoint: Dict[str, object],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    roi_shape = tuple(
        int(value)
        for value in checkpoint[
            "roi_shape"
        ]
    )

    margin = int(
        checkpoint["margin"]
    )

    binary_mask = select_binary_mask(
        multiclass_reference_mask,
        labels,
    )

    region = bbox_from_mask(
        binary_mask,
        margin,
    )

    reference_crop = reference[region]
    binary_crop = binary_mask[region]
    label_crop = (
        multiclass_reference_mask[region]
    )

    reference_network = pad_or_crop_3d(
        reference_crop,
        roi_shape,
    )

    binary_network = pad_or_crop_3d(
        binary_crop,
        roi_shape,
    )

    label_network = pad_or_crop_3d(
        label_crop,
        roi_shape,
    )

    reference_network = robust_normalize(
        reference_network,
        binary_network,
    )

    reference_tensor = (
        torch.from_numpy(
            reference_network
        )[None, None]
        .float()
        .to(device)
    )

    label_tensor = (
        torch.from_numpy(
            label_network.astype(
                np.float32
            )
        )[None, None]
        .to(device)
    )

    predicted_4d = np.zeros(
        dynamic.shape,
        dtype=np.uint8,
    )

    parameters_all = []

    for frame_index in tqdm(
        range(dynamic.shape[3]),
        desc=f"Infer labels {tuple(labels)}",
        leave=False,
    ):
        frame_crop = (
            dynamic[..., frame_index][region]
        )

        frame_network = pad_or_crop_3d(
            frame_crop,
            roi_shape,
        )

        frame_network = robust_normalize(
            frame_network,
            binary_network,
        )

        frame_tensor = (
            torch.from_numpy(
                frame_network
            )[None, None]
            .float()
            .to(device)
        )

        theta, parameters = model(
            reference_tensor,
            frame_tensor,
        )

        warped_labels = warp_volume(
            label_tensor,
            theta,
            mode="nearest",
            padding_mode="zeros",
        )

        warped_network = (
            warped_labels[0, 0]
            .cpu()
            .numpy()
            .round()
            .astype(np.uint8)
        )

        warped_crop = pad_or_crop_3d(
            warped_network,
            reference_crop.shape,
        )

        full_frame = np.zeros(
            reference.shape,
            dtype=np.uint8,
        )

        full_frame[region] = warped_crop
        predicted_4d[..., frame_index] = (
            full_frame
        )

        parameters_all.append(
            parameters[0]
            .cpu()
            .numpy()
        )

    return (
        predicted_4d,
        np.asarray(
            parameters_all,
            dtype=np.float32,
        ),
    )


def combine_eye_predictions(
    right_prediction: np.ndarray,
    left_prediction: np.ndarray,
) -> np.ndarray:
    combined = right_prediction.copy()

    fill = (
        (combined == 0)
        & (left_prediction > 0)
    )
    combined[fill] = left_prediction[fill]

    valid = np.isin(
        combined,
        np.asarray(
            [0, 1, 2, 3, 4]
        ),
    )
    combined[~valid] = 0

    return combined.astype(np.uint8)


def dice_score_binary_numpy(
    prediction: np.ndarray,
    target: np.ndarray,
    epsilon: float = 1e-6,
) -> float:
    prediction_binary = prediction.astype(
        bool
    )
    target_binary = target.astype(
        bool
    )

    intersection = np.logical_and(
        prediction_binary,
        target_binary,
    ).sum()

    denominator = (
        prediction_binary.sum()
        + target_binary.sum()
    )

    if denominator == 0:
        return 1.0

    return float(
        (
            2.0 * intersection
            + epsilon
        )
        / (
            denominator
            + epsilon
        )
    )


def compute_real_dice_rows(
    prediction_4d: np.ndarray,
    target_4d: np.ndarray,
) -> List[Dict[str, float]]:
    if prediction_4d.shape != target_4d.shape:
        raise ValueError(
            "Prediction and target must have "
            f"the same shape, got "
            f"{prediction_4d.shape} and "
            f"{target_4d.shape}."
        )

    rows: List[Dict[str, float]] = []

    for frame_index in range(
        prediction_4d.shape[3]
    ):
        prediction = (
            prediction_4d[..., frame_index]
        )
        target = (
            target_4d[..., frame_index]
        )

        row: Dict[str, float] = {
            "frame": float(
                frame_index + 1
            )
        }

        label_scores = []

        for label in ALL_LABELS:
            score = (
                dice_score_binary_numpy(
                    prediction == label,
                    target == label,
                )
            )

            row[
                f"dice_label_{label}"
            ] = score
            label_scores.append(score)

        row["dice_macro_1to4"] = float(
            np.mean(label_scores)
        )

        row["dice_foreground"] = (
            dice_score_binary_numpy(
                prediction > 0,
                target > 0,
            )
        )

        rows.append(row)

    return rows


def save_rows_to_csv(
    rows: Sequence[Dict[str, float]],
    output_path: Path,
) -> None:
    if not rows:
        return

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(
                rows[0].keys()
            ),
        )
        writer.writeheader()
        writer.writerows(rows)


def summarize_rows(
    rows: Sequence[Dict[str, float]],
) -> Dict[str, float]:
    if not rows:
        return {}

    keys = [
        key
        for key in rows[0].keys()
        if key != "frame"
    ]

    return {
        key: float(
            np.mean(
                [row[key] for row in rows]
            )
        )
        for key in keys
    }


def infer_command(
    args: argparse.Namespace,
) -> None:
    data_root = Path(args.data_root)
    model_directory = Path(
        args.model_dir
    )

    device = torch.device(
        args.device
        if args.device
        else (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    )

    right_model, right_checkpoint = (
        load_trained_model(
            model_directory
            / "right"
            / "best.pt",
            device,
        )
    )

    left_model, left_checkpoint = (
        load_trained_model(
            model_directory
            / "left"
            / "best.pt",
            device,
        )
    )

    subjects = discover_subjects(
        data_root,
        subject_ids=args.subject_ids,
    )

    if args.subjects:
        requested = set(args.subjects)
        subjects = [
            subject
            for subject in subjects
            if subject.subject_id in requested
        ]

    for subject in subjects:
        reference, _ = load_nifti(
            subject.reference_path
        )
        raw_mask, _ = load_nifti(
            subject.mask_path
        )
        dynamic, dynamic_nii = load_nifti(
            subject.dynamic_path
        )

        if dynamic.ndim != 4:
            raise ValueError(
                f"{subject.subject_id}: "
                f"rdynamic must be 4D."
            )

        if (
            reference.shape != raw_mask.shape
            or reference.shape
            != dynamic.shape[:3]
        ):
            raise ValueError(
                f"{subject.subject_id}: "
                f"spatial shape mismatch: "
                f"meandyn={reference.shape}, "
                f"Eye_mask={raw_mask.shape}, "
                f"rdynamic={dynamic.shape}."
            )

        multiclass_reference_mask = (
            select_multiclass_mask(
                raw_mask,
                ALL_LABELS,
            )
        )

        (
            right_prediction,
            right_parameters,
        ) = infer_one_eye(
            reference=reference,
            dynamic=dynamic,
            multiclass_reference_mask=(
                multiclass_reference_mask
            ),
            labels=RIGHT_LABELS,
            model=right_model,
            checkpoint=right_checkpoint,
            device=device,
        )

        (
            left_prediction,
            left_parameters,
        ) = infer_one_eye(
            reference=reference,
            dynamic=dynamic,
            multiclass_reference_mask=(
                multiclass_reference_mask
            ),
            labels=LEFT_LABELS,
            model=left_model,
            checkpoint=left_checkpoint,
            device=device,
        )

        combined_prediction = (
            combine_eye_predictions(
                right_prediction,
                left_prediction,
            )
        )

        output_path = (
            subject.folder
            / (
                f"{subject.subject_id}"
                "_eye_roi_1to4_60f_pred.nii.gz"
            )
        )

        output_nifti = nib.Nifti1Image(
            combined_prediction,
            affine=dynamic_nii.affine,
            header=dynamic_nii.header.copy(),
        )
        output_nifti.set_data_dtype(
            np.uint8
        )
        nib.save(
            output_nifti,
            str(output_path),
        )

        np.save(
            subject.folder
            / (
                f"{subject.subject_id}"
                "_right_rigid_params.npy"
            ),
            right_parameters,
        )

        np.save(
            subject.folder
            / (
                f"{subject.subject_id}"
                "_left_rigid_params.npy"
            ),
            left_parameters,
        )

        print(
            f"Saved segmentation mask: "
            f"{output_path}"
        )

        ground_truth_path = None

        if args.ground_truth_name:
            ground_truth_path = find_nii(
                subject.folder,
                args.ground_truth_name,
            )

        if ground_truth_path is not None:
            ground_truth, _ = load_nifti(
                ground_truth_path
            )

            ground_truth = np.rint(
                ground_truth
            ).astype(np.uint8)

            ground_truth[
                ~np.isin(
                    ground_truth,
                    np.asarray(
                        [0, 1, 2, 3, 4]
                    ),
                )
            ] = 0

            dice_rows = (
                compute_real_dice_rows(
                    combined_prediction,
                    ground_truth,
                )
            )

            dice_csv_path = (
                subject.folder
                / (
                    f"{subject.subject_id}"
                    "_real_dice.csv"
                )
            )

            save_rows_to_csv(
                dice_rows,
                dice_csv_path,
            )

            summary = summarize_rows(
                dice_rows
            )

            summary_path = (
                subject.folder
                / (
                    f"{subject.subject_id}"
                    "_real_dice_summary.json"
                )
            )

            with open(
                summary_path,
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    summary,
                    file,
                    indent=2,
                )

            print(
                "Real frame Dice: "
                f"foreground="
                f"{summary['dice_foreground']:.4f}, "
                f"macro 1-4="
                f"{summary['dice_macro_1to4']:.4f}"
            )


# ============================================================================
# Command-line interface
# ============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Subject-level cross-validation and "
            "4D inference for rigid eye ROI "
            "labels 1-4."
        )
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    training = subparsers.add_parser(
        "train-cv"
    )

    training.add_argument(
        "--data-root",
        required=True,
        help="Root containing one subdirectory per subject.",
    )
    training.add_argument(
        "--subject-ids",
        nargs="*",
        default=None,
        help=(
            "Optional subject folder list. By default, the 11 "
            "configured subjects are used."
        ),
    )
    training.add_argument(
        "--output-dir",
        required=True,
    )
    training.add_argument(
        "--folds",
        type=int,
        default=5,
    )
    training.add_argument(
        "--roi-shape",
        nargs=3,
        type=int,
        default=[64, 64, 64],
        metavar=("D", "H", "W"),
    )
    training.add_argument(
        "--margin",
        type=int,
        default=12,
    )
    training.add_argument(
        "--max-rotation-degrees",
        type=float,
        default=12.0,
    )
    training.add_argument(
        "--max-translation-voxels",
        type=float,
        default=4.0,
    )
    training.add_argument(
        "--epochs",
        type=int,
        default=80,
    )
    training.add_argument(
        "--final-epochs",
        type=int,
        default=80,
    )
    training.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )
    training.add_argument(
        "--samples-per-subject",
        type=int,
        default=100,
    )
    training.add_argument(
        "--validation-samples-per-subject",
        type=int,
        default=30,
    )
    training.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
    )
    training.add_argument(
        "--weight-decay",
        type=float,
        default=1e-5,
    )
    training.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )
    training.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    training.add_argument(
        "--device",
        default=None,
    )
    training.add_argument(
        "--skip-final-training",
        action="store_true",
    )
    training.set_defaults(
        function=train_cv_command
    )

    inference = subparsers.add_parser(
        "infer"
    )
    inference.add_argument(
        "--data-root",
        required=True,
        help="Root containing one subdirectory per subject.",
    )
    inference.add_argument(
        "--subject-ids",
        nargs="*",
        default=None,
        help=(
            "Optional subject folder list. By default, the 11 "
            "configured subjects are used."
        ),
    )
    inference.add_argument(
        "--model-dir",
        required=True,
    )
    inference.add_argument(
        "--subjects",
        nargs="*",
        default=None,
    )
    inference.add_argument(
        "--ground-truth-name",
        default=None,
        help=(
            "Optional NIfTI stem of a real "
            "4D ground-truth mask in each "
            "subject folder, such as "
            "rdynamic_mask."
        ),
    )
    inference.add_argument(
        "--device",
        default=None,
    )
    inference.set_defaults(
        function=infer_command
    )

    return parser


def main() -> None:
    parser = build_parser()
    arguments = parser.parse_args()
    arguments.function(arguments)


if __name__ == "__main__":
    main()
