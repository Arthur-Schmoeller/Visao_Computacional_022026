#!/usr/bin/env python3
"""Segmentacao semantica de danos no RDD2022 com U-Net (PyTorch).

IMPORTANTE SOBRE OS ROTULOS:
O RDD2022 original fornece anotacoes Pascal VOC com bounding boxes (XML),
nao mascaras de segmentacao pixel a pixel. Para permitir um experimento de
segmentacao semantica, este script converte cada caixa em um retangulo da
classe correspondente (pseudo-mascara). Portanto, a rede aprende uma
aproximacao baseada nas caixas, e nao o contorno real do dano.

O custo computacional e medido SOMENTE no comando `infer`: tempo de inferencia,
tempo de CPU do processo e memoria RAM/GPU observada durante o uso do modelo.
O treinamento nao grava metricas de consumo computacional.

Exemplos:
  Treinar:
    python rdd2022_semantic_segmentation.py train \
      --dataset /caminho/RDD2022 --output resultados_ia \
      --epochs 30 --batch-size 4 --img-size 512

  Testar inferencia:
    python rdd2022_semantic_segmentation.py infer \
      --checkpoint resultados_ia/checkpoints/best_model.pth \
      --input /caminho/RDD2022/India/test --output resultados_inferencia \
      --limit 200
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CLASS_NAMES = ["background", "D00", "D10", "D20", "D40"]
CLASS_DESCRIPTIONS = {
    "D00": "trinca longitudinal",
    "D10": "trinca transversal",
    "D20": "trinca tipo couro de jacare",
    "D40": "buraco",
}
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES) if i > 0}
IGNORE_INDEX = 255

# Cores BGR para desenhar as classes nas imagens de resultado.
CLASS_COLORS = {
    1: (40, 80, 255),    # D00
    2: (0, 165, 255),    # D10
    3: (0, 220, 220),    # D20
    4: (220, 50, 220),   # D40
}


@dataclass
class VocObject:
    label: str
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class Sample:
    image_path: Path
    xml_path: Path


@dataclass
class LetterboxInfo:
    original_width: int
    original_height: int
    resized_width: int
    resized_height: int
    pad_left: int
    pad_top: int
    scale: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda foi informado, mas CUDA nao esta disponivel.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def common_parent_score(path_a: Path, path_b: Path) -> int:
    common = 0
    for a, b in zip(path_a.parent.parts, path_b.parent.parts):
        if a != b:
            break
        common += 1
    return common


def build_xml_index(root: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for xml_path in root.rglob("*"):
        if xml_path.is_file() and xml_path.suffix.lower() == ".xml":
            index.setdefault(xml_path.stem.lower(), []).append(xml_path)
    return index


def find_xml(image_path: Path, xml_index: dict[str, list[Path]]) -> Optional[Path]:
    direct = image_path.with_suffix(".xml")
    if direct.exists():
        return direct
    candidates = xml_index.get(image_path.stem.lower(), [])
    if not candidates:
        return None
    return max(candidates, key=lambda p: common_parent_score(image_path, p))


def discover_images(root: Path, split: str) -> list[Path]:
    if root.is_file():
        if root.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"O arquivo informado nao parece ser uma imagem: {root}")
        return [root]

    all_images = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if split == "all":
        return all_images

    selected = [p for p in all_images if split.lower() in {part.lower() for part in p.parts}]
    if selected:
        return selected
    if root.name.lower() == split.lower():
        return all_images

    print(
        f"[AVISO] Nao encontrei uma pasta '{split}' dentro de {root}. "
        "Vou considerar todas as imagens encontradas.",
        file=sys.stderr,
    )
    return all_images


def discover_samples(dataset_root: Path, split: str) -> list[Sample]:
    images = discover_images(dataset_root, split)
    xml_index = build_xml_index(dataset_root)
    samples: list[Sample] = []
    missing_xml = 0
    for image_path in images:
        xml_path = find_xml(image_path, xml_index)
        if xml_path is None:
            missing_xml += 1
            continue
        samples.append(Sample(image_path=image_path, xml_path=xml_path))

    if missing_xml:
        print(
            f"[AVISO] {missing_xml} imagem(ns) foram ignoradas porque nao possuem XML. "
            "O treino supervisionado precisa das anotacoes.",
            file=sys.stderr,
        )
    return samples


def parse_voc_xml(xml_path: Path) -> list[VocObject]:
    objects: list[VocObject] = []
    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError) as exc:
        print(f"[AVISO] XML invalido {xml_path}: {exc}", file=sys.stderr)
        return objects

    for obj in root.findall("object"):
        label = (obj.findtext("name") or "").strip().upper()
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        try:
            x1 = float(bnd.findtext("xmin", "0"))
            y1 = float(bnd.findtext("ymin", "0"))
            x2 = float(bnd.findtext("xmax", "0"))
            y2 = float(bnd.findtext("ymax", "0"))
        except (TypeError, ValueError):
            continue
        if x2 > x1 and y2 > y1:
            objects.append(VocObject(label, x1, y1, x2, y2))
    return objects


def letterbox_image(
    image_bgr: np.ndarray,
    target_size: int,
    interpolation: int = cv2.INTER_LINEAR,
) -> tuple[np.ndarray, LetterboxInfo]:
    height, width = image_bgr.shape[:2]
    scale = min(target_size / width, target_size / height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = cv2.resize(image_bgr, (new_width, new_height), interpolation=interpolation)

    pad_left = (target_size - new_width) // 2
    pad_right = target_size - new_width - pad_left
    pad_top = (target_size - new_height) // 2
    pad_bottom = target_size - new_height - pad_top

    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    canvas[pad_top:pad_top + new_height, pad_left:pad_left + new_width] = resized
    info = LetterboxInfo(
        original_width=width,
        original_height=height,
        resized_width=new_width,
        resized_height=new_height,
        pad_left=pad_left,
        pad_top=pad_top,
        scale=scale,
    )
    return canvas, info


def make_box_mask(
    objects: list[VocObject],
    original_width: int,
    original_height: int,
    target_size: int,
    info: LetterboxInfo,
) -> np.ndarray:
    """Converte caixas XML em pseudo-mascara semantica retangular.

    Pixels pertencentes a classes fora das quatro escolhidas recebem IGNORE_INDEX,
    para nao ensinar a rede que outros danos sao necessariamente asfalto normal.
    """
    mask = np.zeros((target_size, target_size), dtype=np.uint8)

    for item in objects:
        x1 = int(np.floor(item.x1 * info.scale + info.pad_left))
        y1 = int(np.floor(item.y1 * info.scale + info.pad_top))
        x2 = int(np.ceil(item.x2 * info.scale + info.pad_left))
        y2 = int(np.ceil(item.y2 * info.scale + info.pad_top))

        x1 = max(info.pad_left, min(info.pad_left + info.resized_width - 1, x1))
        y1 = max(info.pad_top, min(info.pad_top + info.resized_height - 1, y1))
        x2 = max(x1 + 1, min(info.pad_left + info.resized_width, x2))
        y2 = max(y1 + 1, min(info.pad_top + info.resized_height, y2))
        region = mask[y1:y2, x1:x2]

        class_id = CLASS_TO_ID.get(item.label)
        if class_id is None:
            region[region == 0] = IGNORE_INDEX
            continue

        # Pixels de uma caixa alvo recebem sua classe. Sobreposicoes entre
        # classes diferentes sao ignoradas por serem ambiguas.
        empty = region == 0
        region[empty] = class_id
        conflict = (region != class_id) & (region != 0) & (region != IGNORE_INDEX)
        region[conflict] = IGNORE_INDEX

    return mask


def normalize_image(image_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255.0
    # Normalizacao fixa, igual no treino e na inferencia.
    return (tensor - 0.5) / 0.5


class RoadDamageDataset(Dataset):
    def __init__(self, samples: list[Sample], image_size: int, augment: bool = False):
        self.samples = samples
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Nao foi possivel abrir a imagem: {sample.image_path}")

        h, w = image.shape[:2]
        boxed, info = letterbox_image(image, self.image_size)
        objects = parse_voc_xml(sample.xml_path)
        mask = make_box_mask(objects, w, h, self.image_size, info)

        if self.augment and random.random() < 0.5:
            boxed = cv2.flip(boxed, 1)
            mask = cv2.flip(mask, 1)
        if self.augment and random.random() < 0.35:
            alpha = random.uniform(0.85, 1.15)
            beta = random.randint(-12, 12)
            boxed = cv2.convertScaleAbs(boxed, alpha=alpha, beta=beta)

        image_tensor = normalize_image(boxed)
        mask_tensor = torch.from_numpy(mask.astype(np.int64, copy=False))
        return image_tensor, mask_tensor


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class Up(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels // 2 + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """U-Net compacta para segmentacao semantica de cinco classes."""

    def __init__(self, num_classes: int = 5, base_channels: int = 16):
        super().__init__()
        b = base_channels
        self.inc = DoubleConv(3, b)
        self.down1 = Down(b, b * 2)
        self.down2 = Down(b * 2, b * 4)
        self.down3 = Down(b * 4, b * 8)
        self.down4 = Down(b * 8, b * 16)
        self.up1 = Up(b * 16, b * 8, b * 8)
        self.up2 = Up(b * 8, b * 4, b * 4)
        self.up3 = Up(b * 4, b * 2, b * 2)
        self.up4 = Up(b * 2, b, b)
        self.outc = nn.Conv2d(b, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


def calculate_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    num_classes: int = 5,
) -> tuple[float, list[float]]:
    """mIoU das classes de dano (exclui background e pixels ignorados)."""
    pred = prediction.reshape(-1)
    true = target.reshape(-1)
    valid = true != IGNORE_INDEX
    pred = pred[valid]
    true = true[valid]
    ious: list[float] = []
    for class_id in range(1, num_classes):
        pred_class = pred == class_id
        true_class = true == class_id
        intersection = torch.logical_and(pred_class, true_class).sum().item()
        union = torch.logical_or(pred_class, true_class).sum().item()
        if union > 0:
            ious.append(intersection / union)
    mean_iou = float(np.mean(ious)) if ious else 0.0
    return mean_iou, ious


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_batches = 0
    all_ious: list[float] = []

    context = torch.enable_grad if training else torch.no_grad
    with context():
        for images, masks in loader:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            masks = masks.to(device, non_blocking=(device.type == "cuda"))

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, masks)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += float(loss.detach().item())
            total_batches += 1
            predictions = torch.argmax(logits.detach(), dim=1)
            batch_iou, _ = calculate_metrics(predictions.cpu(), masks.detach().cpu())
            all_ious.append(batch_iou)

    avg_loss = total_loss / max(1, total_batches)
    avg_miou = float(np.mean(all_ious)) if all_ious else 0.0
    return avg_loss, avg_miou


def save_checkpoint(
    path: Path,
    model: nn.Module,
    args: argparse.Namespace,
    epoch: int,
    val_loss: float,
    val_miou: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_names": CLASS_NAMES,
        "class_descriptions": CLASS_DESCRIPTIONS,
        "num_classes": len(CLASS_NAMES),
        "base_channels": args.base_channels,
        "image_size": args.img_size,
        "normalization": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        "epoch": epoch,
        "val_loss": val_loss,
        "val_miou_pseudo_masks": val_miou,
        "annotation_note": "Pascal VOC bounding boxes converted to rectangular pseudo-masks; not pixel-accurate ground truth.",
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def train_command(args: argparse.Namespace) -> int:
    dataset_root = Path(args.dataset).expanduser().resolve()
    output_root = Path(args.output).expanduser().resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset nao encontrado: {dataset_root}")
    if args.img_size % 16 != 0:
        raise ValueError("--img-size precisa ser multiplo de 16 (por exemplo, 384 ou 512).")

    set_seed(args.seed)
    device = choose_device(args.device)
    print(f"[INFO] Dispositivo: {device}")
    samples = discover_samples(dataset_root, args.split)
    if args.limit > 0:
        rng = random.Random(args.seed)
        if args.limit < len(samples):
            samples = sorted(rng.sample(samples, args.limit), key=lambda s: str(s.image_path))
    if len(samples) < 2:
        raise RuntimeError(
            f"Encontrei apenas {len(samples)} imagem(ns) com XML. "
            "Verifique a pasta do dataset e a estrutura das anotacoes."
        )

    rng = random.Random(args.seed)
    shuffled = samples.copy()
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * args.val_ratio)))
    val_count = min(val_count, len(shuffled) - 1)
    val_samples = shuffled[:val_count]
    train_samples = shuffled[val_count:]
    print(f"[INFO] Amostras com XML: {len(samples)} | treino: {len(train_samples)} | validacao: {len(val_samples)}")
    print("[AVISO] Os XMLs contem caixas delimitadoras. As mascaras de treino sao retangulos aproximados.")

    train_dataset = RoadDamageDataset(train_samples, args.img_size, augment=True)
    val_dataset = RoadDamageDataset(val_samples, args.img_size, augment=False)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = UNet(num_classes=len(CLASS_NAMES), base_channels=args.base_channels).to(device)
    class_weights = torch.tensor(args.class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    checkpoint_path = output_root / "checkpoints" / "best_model.pth"
    history_path = output_root / "training_history.csv"
    output_root.mkdir(parents=True, exist_ok=True)
    best_miou = -1.0
    best_loss = float("inf")

    with history_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["epoch", "train_loss", "val_loss", "val_miou_pseudo_masks", "learning_rate"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            train_loss, _ = run_epoch(model, train_loader, criterion, device, optimizer)
            val_loss, val_miou = run_epoch(model, val_loader, criterion, device)
            scheduler.step(val_miou)
            current_lr = float(optimizer.param_groups[0]["lr"])

            writer.writerow({
                "epoch": epoch,
                "train_loss": f"{train_loss:.6f}",
                "val_loss": f"{val_loss:.6f}",
                "val_miou_pseudo_masks": f"{val_miou:.6f}",
                "learning_rate": f"{current_lr:.8g}",
            })
            csv_file.flush()
            print(
                f"[EPOCA {epoch:03d}/{args.epochs}] "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_mIoU(pseudo-mascara)={val_miou:.4f} | lr={current_lr:.2e}"
            )

            # O melhor checkpoint e escolhido pela mIoU de validacao contra
            # pseudo-mascaras retangulares. Em empate, prefere menor val_loss.
            if val_miou > best_miou or (val_miou == best_miou and val_loss < best_loss):
                best_miou = val_miou
                best_loss = val_loss
                save_checkpoint(checkpoint_path, model, args, epoch, val_loss, val_miou)
                print(f"[CHECKPOINT] Melhor modelo salvo em: {checkpoint_path}")

    summary = {
        "checkpoint": str(checkpoint_path),
        "best_epoch": None,
        "best_val_miou_pseudo_masks": best_miou,
        "best_val_loss": best_loss,
        "train_images": len(train_samples),
        "validation_images": len(val_samples),
        "classes": CLASS_NAMES,
        "annotation_limitation": "Metricas de segmentacao comparadas a retangulos derivados de bounding boxes VOC; nao representam IoU com contorno pixel-a-pixel real.",
    }
    # Recupera o epoch salvo no proprio checkpoint.
    best_data = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    summary["best_epoch"] = int(best_data["epoch"])
    with (output_root / "training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n[TREINO CONCLUIDO]")
    print(f"Melhor checkpoint: {checkpoint_path}")
    print("Observacao: training_history.csv guarda perdas e mIoU; nao registra custo de hardware do treinamento.")
    return 0


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 1:
        return mask
    cleaned = np.zeros_like(mask)
    for class_id in range(1, len(CLASS_NAMES)):
        binary = (mask == class_id).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for component_id in range(1, count):
            area = int(stats[component_id, cv2.CC_STAT_AREA])
            if area >= min_area:
                cleaned[labels == component_id] = class_id
    return cleaned


def restore_mask(mask: np.ndarray, info: LetterboxInfo) -> np.ndarray:
    crop = mask[
        info.pad_top:info.pad_top + info.resized_height,
        info.pad_left:info.pad_left + info.resized_width,
    ]
    return cv2.resize(
        crop,
        (info.original_width, info.original_height),
        interpolation=cv2.INTER_NEAREST,
    )


def draw_segmentation(image: np.ndarray, mask: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    output = image.copy()
    colored = image.copy()

    # Aplica uma cor para cada classe de dano.
    for class_id, color in CLASS_COLORS.items():
        selected = mask == class_id

        if not np.any(selected):
            continue

        colored[selected] = color

    # Faz a combinação das imagens completas.
    # Evita aplicar addWeighted diretamente em arrays indexados.
    blended = cv2.addWeighted(
        image,
        1.0 - alpha,
        colored,
        alpha,
        0.0
    )

    # Aplica a sobreposição somente nas regiões identificadas como danos.
    any_damage = mask > 0

    if np.any(any_damage):
        output[any_damage] = blended[any_damage]

    # Desenha os contornos depois da sobreposição para mantê-los visíveis.
    for class_id, color in CLASS_COLORS.items():
        selected = mask == class_id

        if not np.any(selected):
            continue

        contours, _ = cv2.findContours(
            selected.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(output, contours, -1, color, 2)

    return output


def get_input_images(input_path: Path, split: str, limit: int, seed: int) -> list[Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"Entrada nao encontrada: {input_path}")
    images = discover_images(input_path, split)
    if limit > 0 and len(images) > limit:
        rng = random.Random(seed)
        images = sorted(rng.sample(images, limit))
    return images


def safe_relative_path(path: Path, root: Path) -> Path:
    try:
        return path.resolve().relative_to(root.resolve())
    except ValueError:
        return Path(path.name)


def infer_command(args: argparse.Namespace) -> int:
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    input_path = Path(args.input).expanduser().resolve()
    output_root = Path(args.output).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint nao encontrado: {checkpoint_path}")

    device = choose_device(args.device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("class_names") != CLASS_NAMES:
        raise ValueError("As classes do checkpoint nao correspondem as classes esperadas pelo script.")

    model = UNet(
        num_classes=int(checkpoint["num_classes"]),
        base_channels=int(checkpoint["base_channels"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    image_size = int(checkpoint["image_size"])

    images = get_input_images(input_path, args.split, args.limit, args.seed)
    if not images:
        raise RuntimeError(f"Nenhuma imagem encontrada em {input_path}.")

    output_root.mkdir(parents=True, exist_ok=True)
    predictions_root = output_root / "predictions"
    predictions_root.mkdir(parents=True, exist_ok=True)
    resource_csv_path = output_root / "inference_resources.csv"
    regions_csv_path = output_root / "predicted_regions.csv"
    process = psutil.Process(os.getpid())

    resource_fields = [
        "image", "end_to_end_ms", "model_forward_ms", "process_cpu_time_ms",
        "process_cpu_equivalent_percent", "ram_rss_before_mb", "ram_rss_after_mb",
        "ram_delta_mb", "gpu_allocated_after_mb", "gpu_reserved_after_mb",
        "gpu_peak_allocated_mb", "gpu_peak_reserved_mb", "predicted_damage_pixels",
    ]
    region_fields = ["image", "class", "class_description", "x_min", "y_min", "x_max", "y_max", "area_pixels"]

    wall_times: list[float] = []
    model_times: list[float] = []
    cpu_times: list[float] = []
    rss_after_values: list[float] = []
    cpu_percent_values: list[float] = []

    # Warm-up nao entra nas metricas: inicializa kernels e buffers antes da medicao.
    warmup_image = np.full((image_size, image_size, 3), 114, dtype=np.uint8)
    warmup_tensor = normalize_image(warmup_image).unsqueeze(0).to(device)
    with torch.inference_mode():
        _ = model(warmup_tensor)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    with resource_csv_path.open("w", newline="", encoding="utf-8") as resource_file, \
         regions_csv_path.open("w", newline="", encoding="utf-8") as regions_file:
        resource_writer = csv.DictWriter(resource_file, fieldnames=resource_fields)
        regions_writer = csv.DictWriter(regions_file, fieldnames=region_fields)
        resource_writer.writeheader()
        regions_writer.writeheader()

        for index, image_path in enumerate(images, start=1):
            rss_before = process.memory_info().rss / (1024 ** 2)
            cpu_before = sum(process.cpu_times()[:2])
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)

            end_to_end_start = time.perf_counter()
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                print(f"[AVISO] Imagem ignorada (falha de leitura): {image_path}", file=sys.stderr)
                continue
            boxed, info = letterbox_image(image, image_size)
            tensor = normalize_image(boxed).unsqueeze(0).to(device)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            model_start = time.perf_counter()
            with torch.inference_mode():
                logits = model(tensor)
                prediction = torch.argmax(logits, dim=1)[0]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            model_forward_ms = (time.perf_counter() - model_start) * 1000.0

            mask_small = prediction.to("cpu", dtype=torch.uint8).numpy()
            mask_small = remove_small_components(mask_small, args.min_component_area)
            mask = restore_mask(mask_small, info)
            end_to_end_ms = (time.perf_counter() - end_to_end_start) * 1000.0
            cpu_after = sum(process.cpu_times()[:2])
            cpu_time_ms = max(0.0, (cpu_after - cpu_before) * 1000.0)
            cpu_percent = (cpu_time_ms / max(end_to_end_ms, 1e-9)) * 100.0
            rss_after = process.memory_info().rss / (1024 ** 2)

            gpu_allocated = gpu_reserved = gpu_peak_allocated = gpu_peak_reserved = 0.0
            if device.type == "cuda":
                gpu_allocated = torch.cuda.memory_allocated(device) / (1024 ** 2)
                gpu_reserved = torch.cuda.memory_reserved(device) / (1024 ** 2)
                gpu_peak_allocated = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                gpu_peak_reserved = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

            relative = safe_relative_path(image_path, input_path if input_path.is_dir() else image_path.parent)
            output_image_path = predictions_root / relative
            output_image_path = output_image_path.with_suffix(".jpg")
            output_image_path.parent.mkdir(parents=True, exist_ok=True)
            if not args.no_save_images:
                visual = draw_segmentation(image, mask)
                cv2.imwrite(str(output_image_path), visual, [cv2.IMWRITE_JPEG_QUALITY, 92])

            predicted_pixels = int(np.count_nonzero(mask))
            rel_string = str(relative).replace("\\", "/")
            resource_writer.writerow({
                "image": rel_string,
                "end_to_end_ms": f"{end_to_end_ms:.4f}",
                "model_forward_ms": f"{model_forward_ms:.4f}",
                "process_cpu_time_ms": f"{cpu_time_ms:.4f}",
                "process_cpu_equivalent_percent": f"{cpu_percent:.2f}",
                "ram_rss_before_mb": f"{rss_before:.3f}",
                "ram_rss_after_mb": f"{rss_after:.3f}",
                "ram_delta_mb": f"{(rss_after - rss_before):.3f}",
                "gpu_allocated_after_mb": f"{gpu_allocated:.3f}",
                "gpu_reserved_after_mb": f"{gpu_reserved:.3f}",
                "gpu_peak_allocated_mb": f"{gpu_peak_allocated:.3f}",
                "gpu_peak_reserved_mb": f"{gpu_peak_reserved:.3f}",
                "predicted_damage_pixels": predicted_pixels,
            })

            for class_id in range(1, len(CLASS_NAMES)):
                binary = (mask == class_id).astype(np.uint8)
                count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
                for component_id in range(1, count):
                    x = int(stats[component_id, cv2.CC_STAT_LEFT])
                    y = int(stats[component_id, cv2.CC_STAT_TOP])
                    w = int(stats[component_id, cv2.CC_STAT_WIDTH])
                    h = int(stats[component_id, cv2.CC_STAT_HEIGHT])
                    area = int(stats[component_id, cv2.CC_STAT_AREA])
                    regions_writer.writerow({
                        "image": rel_string,
                        "class": CLASS_NAMES[class_id],
                        "class_description": CLASS_DESCRIPTIONS[CLASS_NAMES[class_id]],
                        "x_min": x,
                        "y_min": y,
                        "x_max": x + w,
                        "y_max": y + h,
                        "area_pixels": area,
                    })

            wall_times.append(end_to_end_ms)
            model_times.append(model_forward_ms)
            cpu_times.append(cpu_time_ms)
            rss_after_values.append(rss_after)
            cpu_percent_values.append(cpu_percent)

            if index % 25 == 0 or index == len(images):
                print(f"[INFERENCIA] {index}/{len(images)} imagens processadas")

    if not wall_times:
        raise RuntimeError("Nenhuma imagem valida foi processada.")

    def stats(values: list[float]) -> dict[str, float]:
        arr = np.asarray(values, dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    summary = {
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "images_processed": len(wall_times),
        "image_size": image_size,
        "inference_only_measurements": True,
        "training_cost_recorded": False,
        "end_to_end_ms_per_image": stats(wall_times),
        "model_forward_ms_per_image": stats(model_times),
        "process_cpu_time_ms_per_image": stats(cpu_times),
        "process_cpu_equivalent_percent_per_image": stats(cpu_percent_values),
        "ram_rss_after_mb": stats(rss_after_values),
        "images_per_second_end_to_end": float(1000.0 / np.mean(wall_times)),
        "gpu_memory_metrics_available": device.type == "cuda",
        "note": "RAM RSS e uma amostra antes/depois da inferencia, nao o pico instantaneo. GPU memory e medida pelo PyTorch. CPU equivalente pode passar de 100% em processos multithread.",
    }
    with (output_root / "inference_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n[INFERENCIA CONCLUIDA]")
    print(f"Imagens: {len(wall_times)}")
    print(f"Tempo medio end-to-end: {np.mean(wall_times):.2f} ms/imagem")
    print(f"Forward do modelo: {np.mean(model_times):.2f} ms/imagem")
    print(f"CPU equivalente: {np.mean(cpu_percent_values):.1f}%")
    print(f"RAM RSS media apos inferencia: {np.mean(rss_after_values):.1f} MB")
    print(f"CSV de recursos: {resource_csv_path}")
    print(f"Resumo: {output_root / 'inference_summary.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Segmentacao semantica de danos rodoviarios RDD2022 usando U-Net.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Treina a U-Net e salva o melhor checkpoint.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    train.add_argument("--dataset", required=True, help="Raiz do RDD2022 ou pasta que contem imagens e XMLs.")
    train.add_argument("--output", default="resultados_ia", help="Pasta de saida do treinamento.")
    train.add_argument("--split", choices=("train", "all"), default="train", help="Usa imagens anotadas do split escolhido.")
    train.add_argument("--limit", type=int, default=0, help="Limita imagens (0 = todas).")
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--img-size", type=int, default=512)
    train.add_argument("--base-channels", type=int, default=16, help="Largura da U-Net; diminua para usar menos memoria.")
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument("--val-ratio", type=float, default=0.2)
    train.add_argument("--class-weights", type=float, nargs=5, default=[0.20, 1.0, 1.0, 1.0, 1.5], metavar=("BG", "D00", "D10", "D20", "D40"))
    train.add_argument("--workers", type=int, default=0, help="Workers do DataLoader; 0 e o padrao mais compativel.")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    train.set_defaults(func=train_command)

    infer = subparsers.add_parser("infer", help="Usa o checkpoint para segmentar imagens e medir custo de inferencia.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    infer.add_argument("--checkpoint", required=True, help="Caminho para checkpoints/best_model.pth.")
    infer.add_argument("--input", required=True, help="Imagem individual ou pasta com imagens.")
    infer.add_argument("--output", default="resultados_inferencia", help="Pasta para imagens e metricas.")
    infer.add_argument("--split", choices=("train", "test", "all"), default="test", help="Filtra por nome da pasta quando --input e uma raiz.")
    infer.add_argument("--limit", type=int, default=0, help="Limita imagens (0 = todas).")
    infer.add_argument("--min-component-area", type=int, default=30, help="Remove componentes menores que esta area na mascara de saida do modelo.")
    infer.add_argument("--seed", type=int, default=42)
    infer.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    infer.add_argument("--no-save-images", action="store_true", help="Nao salva imagens de visualizacao; mantem CSVs.")
    infer.set_defaults(func=infer_command)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\n[INTERRUPCAO] Execucao interrompida pelo usuario.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"[ERRO] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
