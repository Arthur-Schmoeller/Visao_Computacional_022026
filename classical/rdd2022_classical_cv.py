#!/usr/bin/env python3
"""Detecção experimental de danos em pavimentos no RDD2022 usando OpenCV.

O algoritmo é puramente clássico: CLAHE, filtro Gaussiano, black-hat
morfológico multiescala, thresholding, fechamento morfológico e contornos.
As anotações Pascal VOC/XML do conjunto de treino são usadas somente para
avaliar os candidatos (não são usadas para gerar as detecções).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import psutil


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DEFAULT_CLASSES = {"D00", "D10", "D20", "D40"}
CLASS_NAMES = {
    "D00": "trinca longitudinal",
    "D10": "trinca transversal",
    "D20": "trinca tipo couro de jacaré",
    "D40": "buraco",
}


@dataclass
class Box:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float = 0.0
    label: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Executa uma linha de base de visão computacional clássica no RDD2022."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Pasta onde o RDD2022 foi extraído (ou uma subpasta como India/train).",
    )
    parser.add_argument(
        "--output",
        default="resultados_classica",
        help="Pasta onde serão salvos os resultados (padrão: resultados_classica).",
    )
    parser.add_argument(
        "--split",
        choices=("train", "test", "all"),
        default="train",
        help="Parte do dataset a processar. 'train' é o padrão porque possui XMLs.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limita a quantidade de imagens (0 = todas). Use 100/200 para o primeiro teste.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="IoU mínimo para considerar um candidato correspondente a uma anotação (padrão: 0.5).",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=25,
        help="Área mínima do contorno em pixels (padrão: 25).",
    )
    parser.add_argument(
        "--min-area-ratio",
        type=float,
        default=0.00002,
        help="Área mínima relativa à imagem (padrão: 0.00002).",
    )
    parser.add_argument(
        "--max-area-ratio",
        type=float,
        default=0.15,
        help="Descarta regiões maiores que esta fração da imagem (padrão: 0.15).",
    )
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.35,
        help="Sobreposição máxima usada para remover caixas duplicadas (padrão: 0.35).",
    )
    parser.add_argument(
        "--classes",
        default="D00,D10,D20,D40",
        help="Classes XML consideradas na avaliação, separadas por vírgula; use 'all' para todas.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="Número de threads OpenCV (padrão: 1, para facilitar comparação de custo).",
    )
    parser.add_argument(
        "--no-save-images",
        action="store_true",
        help="Não salva imagens com caixas desenhadas (economiza espaço e tempo de disco).",
    )
    parser.add_argument(
        "--save-masks",
        action="store_true",
        help="Também salva a máscara binária gerada pelo processamento clássico.",
    )
    return parser.parse_args()


def discover_images(dataset_root: Path, split: str) -> list[Path]:
    images = sorted(
        p for p in dataset_root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if split == "all":
        return images

    selected = [p for p in images if split.lower() in {part.lower() for part in p.parts}]
    if selected:
        return selected

    # Permite apontar diretamente para .../train ou .../test.
    if dataset_root.name.lower() == split.lower():
        return images

    print(
        f"[AVISO] Não encontrei uma pasta chamada '{split}' abaixo de {dataset_root}. "
        "Vou processar as imagens encontradas nessa pasta.",
        file=sys.stderr,
    )
    return images


def build_xml_index(dataset_root: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = defaultdict(list)
    for xml_path in dataset_root.rglob("*.xml"):
        index[xml_path.stem.lower()].append(xml_path)
    return index


def common_parent_score(path_a: Path, path_b: Path) -> int:
    parts_a = path_a.parent.parts
    parts_b = path_b.parent.parts
    common = 0
    for a, b in zip(parts_a, parts_b):
        if a != b:
            break
        common += 1
    return common


def find_annotation(image_path: Path, xml_index: dict[str, list[Path]]) -> Optional[Path]:
    direct = image_path.with_suffix(".xml")
    if direct.exists():
        return direct
    candidates = xml_index.get(image_path.stem.lower(), [])
    if not candidates:
        return None
    # Em caso de nomes repetidos entre países, escolhe o XML no caminho mais próximo.
    return max(candidates, key=lambda p: common_parent_score(image_path, p))


def parse_voc_xml(
    xml_path: Path,
    image_width: int,
    image_height: int,
    allowed_classes: Optional[set[str]],
) -> list[Box]:
    boxes: list[Box] = []
    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError) as exc:
        print(f"[AVISO] Não foi possível ler {xml_path}: {exc}", file=sys.stderr)
        return boxes

    for obj in root.findall("object"):
        label = (obj.findtext("name") or "").strip().upper()
        if allowed_classes is not None and label not in allowed_classes:
            continue
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        try:
            x1 = int(float(bnd.findtext("xmin", "0")))
            y1 = int(float(bnd.findtext("ymin", "0")))
            x2 = int(float(bnd.findtext("xmax", "0")))
            y2 = int(float(bnd.findtext("ymax", "0")))
        except (TypeError, ValueError):
            continue

        x1 = max(0, min(image_width - 1, x1))
        y1 = max(0, min(image_height - 1, y1))
        x2 = max(0, min(image_width, x2))
        y2 = max(0, min(image_height, y2))
        if x2 > x1 and y2 > y1:
            boxes.append(Box(x1, y1, x2, y2, label=label))
    return boxes


def box_iou(a: Box, b: Box) -> float:
    x_left = max(a.x1, b.x1)
    y_top = max(a.y1, b.y1)
    x_right = min(a.x2, b.x2)
    y_bottom = min(a.y2, b.y2)
    if x_right <= x_left or y_bottom <= y_top:
        return 0.0
    intersection = (x_right - x_left) * (y_bottom - y_top)
    area_a = max(0, a.x2 - a.x1) * max(0, a.y2 - a.y1)
    area_b = max(0, b.x2 - b.x1) * max(0, b.y2 - b.y1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def non_max_suppression(boxes: list[Box], iou_threshold: float) -> list[Box]:
    if not boxes:
        return []
    remaining = sorted(boxes, key=lambda b: b.score, reverse=True)
    kept: list[Box] = []
    while remaining:
        current = remaining.pop(0)
        kept.append(current)
        remaining = [b for b in remaining if box_iou(current, b) < iou_threshold]
    return kept


def detect_candidates(
    image_bgr: np.ndarray,
    min_area: int,
    min_area_ratio: float,
    max_area_ratio: float,
    nms_iou: float,
) -> tuple[list[Box], np.ndarray, float]:
    """Retorna caixas candidatas, máscara binária e limiar Otsu utilizado."""
    height, width = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # O black-hat já mede contraste local (regiões escuras em relação à
    # vizinhança). Evitamos CLAHE nesta etapa para não amplificar a textura
    # do asfalto e criar uma quantidade excessiva de falsos candidatos.
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Escalas maiores permitem realçar tanto trincas quanto regiões escuras
    # mais largas, como partes de um buraco.
    response = np.zeros_like(blurred)
    max_kernel = max(3, min(height, width) // 2)
    if max_kernel % 2 == 0:
        max_kernel -= 1
    for requested_size in (17, 31, 51):
        size = min(requested_size, max_kernel)
        if size % 2 == 0:
            size -= 1
        size = max(3, size)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        blackhat = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, kernel)
        response = cv2.max(response, blackhat)

    otsu_threshold, _ = cv2.threshold(
        response, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    # Evita um limiar zero em imagens com resposta quase uniforme.
    effective_threshold = max(float(otsu_threshold), 6.0)
    _, binary = cv2.threshold(
        response, effective_threshold, 255, cv2.THRESH_BINARY
    )

    # Une pequenos segmentos próximos sem depender de uma rede neural.
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, close_kernel, iterations=2
    )

    contours, _ = cv2.findContours(
        cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    image_area = float(width * height)
    min_allowed_area = max(float(min_area), image_area * min_area_ratio)
    max_allowed_area = image_area * max_area_ratio

    candidates: list[Box] = []
    for contour in contours:
        contour_area = float(cv2.contourArea(contour))
        if contour_area < min_allowed_area or contour_area > max_allowed_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 3 or h < 3:
            continue

        # Intensidade média da resposta black-hat dentro do contorno.
        contour_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(contour_mask, [contour], -1, 255, thickness=-1)
        mean_response = cv2.mean(response, mask=contour_mask)[0]
        score = float(mean_response * (1.0 + min(math.log1p(contour_area) / 10.0, 2.0)))
        candidates.append(Box(x, y, x + w, y + h, score=score))

    return non_max_suppression(candidates, nms_iou), cleaned, effective_threshold


def match_detections(
    predictions: list[Box], ground_truth: list[Box], iou_threshold: float
) -> tuple[int, int, int]:
    """Associação classe-agnóstica: uma predição pode casar com uma anotação."""
    possible_matches: list[tuple[float, int, int]] = []
    for pred_idx, pred in enumerate(predictions):
        for gt_idx, gt in enumerate(ground_truth):
            iou = box_iou(pred, gt)
            if iou >= iou_threshold:
                possible_matches.append((iou, pred_idx, gt_idx))

    possible_matches.sort(reverse=True)
    used_predictions: set[int] = set()
    used_ground_truth: set[int] = set()
    for _, pred_idx, gt_idx in possible_matches:
        if pred_idx not in used_predictions and gt_idx not in used_ground_truth:
            used_predictions.add(pred_idx)
            used_ground_truth.add(gt_idx)

    tp = len(used_predictions)
    fp = len(predictions) - tp
    fn = len(ground_truth) - len(used_ground_truth)
    return tp, fp, fn


def safe_ratio(numerator: int | float, denominator: int | float) -> Optional[float]:
    return numerator / denominator if denominator else None


def draw_results(
    image: np.ndarray, predictions: list[Box], ground_truth: list[Box]
) -> np.ndarray:
    output = image.copy()
    # Verde: anotação original do dataset. Vermelho: candidato encontrado pelo algoritmo.
    for box in ground_truth:
        cv2.rectangle(output, (box.x1, box.y1), (box.x2, box.y2), (0, 200, 0), 2)
        label = f"GT {box.label}" if box.label else "GT"
        cv2.putText(
            output, label, (box.x1, max(18, box.y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 200, 0), 1, cv2.LINE_AA
        )
    for idx, box in enumerate(predictions, start=1):
        cv2.rectangle(output, (box.x1, box.y1), (box.x2, box.y2), (0, 0, 255), 2)
        cv2.putText(
            output, f"CV {idx}", (box.x1, min(output.shape[0] - 5, box.y2 + 16)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 255), 1, cv2.LINE_AA
        )
    return output


def write_summary(
    output_dir: Path,
    rows: list[dict],
    total_wall_s: float,
    total_cpu_s: float,
    max_rss_mb: float,
    iou_threshold: float,
    cv_threads: int,
) -> dict:
    annotated_rows = [r for r in rows if r["tem_anotacao"]]
    total_tp = sum(int(r["TP"]) for r in annotated_rows)
    total_fp = sum(int(r["FP"]) for r in annotated_rows)
    total_fn = sum(int(r["FN"]) for r in annotated_rows)
    precision = safe_ratio(total_tp, total_tp + total_fp)
    recall = safe_ratio(total_tp, total_tp + total_fn)
    f1 = safe_ratio(2 * precision * recall, precision + recall) if precision is not None and recall is not None and (precision + recall) else None

    image_times = [float(r["tempo_processamento_s"]) for r in rows]
    cpu_times = [float(r["tempo_cpu_s"]) for r in rows]
    summary = {
        "imagens_processadas": len(rows),
        "imagens_com_anotacao_xml": len(annotated_rows),
        "iou_minimo_avaliacao": iou_threshold,
        "threads_opencv": cv_threads,
        "tempo_total_execucao_s_inclui_saida": total_wall_s,
        "tempo_cpu_total_s_por_imagens": sum(cpu_times),
        "tempo_parede_total_processamento_s": sum(image_times),
        "imagens_por_segundo_processamento": safe_ratio(len(rows), sum(image_times)),
        "tempo_medio_por_imagem_s": statistics.mean(image_times) if image_times else None,
        "tempo_mediano_por_imagem_s": statistics.median(image_times) if image_times else None,
        "tempo_p95_por_imagem_s": float(np.percentile(image_times, 95)) if image_times else None,
        "tempo_cpu_medio_por_imagem_s": statistics.mean(cpu_times) if cpu_times else None,
        "memoria_rss_maxima_observada_mb": max_rss_mb,
        "avaliacao_global_classe_agnostica": {
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn,
            "precisao": precision,
            "recall": recall,
            "F1": f1,
        },
        "observacao": (
            "As métricas são calculadas apenas nas imagens com XML. A avaliação é classe-agnóstica: "
            "mede se uma região candidata coincide com algum dano anotado, não se D00/D10/D20/D40 "
            "foi classificado corretamente."
        ),
    }

    with (output_dir / "resumo.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    def pct(value: Optional[float]) -> str:
        return "N/A" if value is None else f"{value * 100:.2f}%"

    report = [
        "RESUMO — VISÃO COMPUTACIONAL CLÁSSICA / RDD2022",
        "=" * 56,
        f"Imagens processadas: {len(rows)}",
        f"Imagens com XML: {len(annotated_rows)}",
        f"Tempo total de execução (inclui gravação): {total_wall_s:.3f} s",
        f"Tempo de processamento acumulado: {sum(image_times):.3f} s",
        f"Tempo de CPU acumulado nas imagens: {sum(cpu_times):.3f} s",
        f"Tempo médio por imagem: {statistics.mean(image_times):.4f} s" if image_times else "Tempo médio por imagem: N/A",
        f"Imagens por segundo: {len(rows) / sum(image_times):.2f}" if sum(image_times) else "Imagens por segundo: N/A",
        f"Memória RSS máxima observada: {max_rss_mb:.2f} MB",
        "",
        f"Avaliação classe-agnóstica (IoU >= {iou_threshold:.2f}):",
        f"  TP={total_tp} | FP={total_fp} | FN={total_fn}",
        f"  Precisão: {pct(precision)}",
        f"  Recall:   {pct(recall)}",
        f"  F1-score: {pct(f1)}",
        "",
        "IMPORTANTE: o algoritmo não classifica D00/D10/D20/D40. Ele apenas propõe regiões.",
        "As métricas acima medem localização aproximada contra as caixas XML do treino.",
    ]
    (output_dir / "resumo.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    args = parse_args()
    dataset_root = Path(args.dataset).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()

    if not dataset_root.exists() or not dataset_root.is_dir():
        print(f"[ERRO] Pasta do dataset não encontrada: {dataset_root}", file=sys.stderr)
        return 2
    if not (0.0 < args.iou <= 1.0):
        print("[ERRO] --iou deve estar no intervalo (0, 1].", file=sys.stderr)
        return 2
    if args.limit < 0 or args.min_area < 1 or args.threads < 1:
        print("[ERRO] --limit deve ser >= 0; --min-area e --threads devem ser >= 1.", file=sys.stderr)
        return 2

    allowed_classes = None if args.classes.strip().lower() == "all" else {
        item.strip().upper() for item in args.classes.split(",") if item.strip()
    }
    if allowed_classes == set():
        print("[ERRO] --classes não pode ser vazio (use 'all' para todas).", file=sys.stderr)
        return 2

    cv2.setNumThreads(args.threads)
    output_dir.mkdir(parents=True, exist_ok=True)
    images = discover_images(dataset_root, args.split)
    if args.limit:
        images = images[: args.limit]
    if not images:
        print(f"[ERRO] Nenhuma imagem encontrada em {dataset_root}.", file=sys.stderr)
        return 2

    print(f"[INFO] Dataset: {dataset_root}")
    print(f"[INFO] Imagens selecionadas: {len(images)} | split={args.split}")
    print(f"[INFO] OpenCV: {cv2.__version__} | threads={args.threads}")
    print("[INFO] Analisando anotações XML...")
    xml_index = build_xml_index(dataset_root)
    process = psutil.Process()
    rss_start_mb = process.memory_info().rss / (1024 * 1024)
    max_rss_mb = rss_start_mb

    csv_path = output_dir / "metricas_por_imagem.csv"
    fields = [
        "imagem", "largura", "altura", "tem_anotacao", "n_anotacoes", "n_candidatos",
        "TP", "FP", "FN", "precisao", "recall", "F1",
        "tempo_processamento_s", "tempo_cpu_s", "uso_cpu_estimado_pct", "memoria_rss_mb",
        "limiar_blackhat",
    ]
    rows: list[dict] = []
    failed_images: list[str] = []
    total_start = time.perf_counter()
    total_cpu_start = time.process_time()

    with csv_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()

        for index, image_path in enumerate(images, start=1):
            wall_start = time.perf_counter()
            cpu_start = time.process_time()
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                failed_images.append(str(image_path))
                print(f"[AVISO] Não foi possível abrir: {image_path}", file=sys.stderr)
                continue

            height, width = image.shape[:2]
            predictions, mask, threshold = detect_candidates(
                image,
                min_area=args.min_area,
                min_area_ratio=args.min_area_ratio,
                max_area_ratio=args.max_area_ratio,
                nms_iou=args.nms_iou,
            )
            xml_path = find_annotation(image_path, xml_index)
            has_annotation = xml_path is not None
            ground_truth = (
                parse_voc_xml(xml_path, width, height, allowed_classes)
                if xml_path is not None else []
            )

            if has_annotation:
                tp, fp, fn = match_detections(predictions, ground_truth, args.iou)
                precision = safe_ratio(tp, tp + fp)
                recall = safe_ratio(tp, tp + fn)
                f1 = (
                    2 * precision * recall / (precision + recall)
                    if precision is not None and recall is not None and (precision + recall)
                    else None
                )
            else:
                # Sem XML não há como saber quais detecções são verdadeiros/falsos positivos.
                tp = fp = fn = 0
                precision = recall = f1 = None

            elapsed_wall = time.perf_counter() - wall_start
            elapsed_cpu = time.process_time() - cpu_start
            rss_mb = process.memory_info().rss / (1024 * 1024)
            max_rss_mb = max(max_rss_mb, rss_mb)
            cpu_percent = (elapsed_cpu / elapsed_wall * 100.0) if elapsed_wall > 0 else 0.0

            try:
                relative_image = image_path.relative_to(dataset_root).as_posix()
            except ValueError:
                relative_image = image_path.name
            row = {
                "imagem": relative_image,
                "largura": width,
                "altura": height,
                "tem_anotacao": has_annotation,
                "n_anotacoes": len(ground_truth) if has_annotation else "",
                "n_candidatos": len(predictions),
                "TP": tp if has_annotation else "",
                "FP": fp if has_annotation else "",
                "FN": fn if has_annotation else "",
                "precisao": f"{precision:.6f}" if precision is not None else "",
                "recall": f"{recall:.6f}" if recall is not None else "",
                "F1": f"{f1:.6f}" if f1 is not None else "",
                "tempo_processamento_s": f"{elapsed_wall:.6f}",
                "tempo_cpu_s": f"{elapsed_cpu:.6f}",
                "uso_cpu_estimado_pct": f"{cpu_percent:.2f}",
                "memoria_rss_mb": f"{rss_mb:.2f}",
                "limiar_blackhat": f"{threshold:.2f}",
            }
            writer.writerow(row)
            rows.append(row)

            if not args.no_save_images:
                annotated = draw_results(image, predictions, ground_truth)
                relative_path = Path(relative_image)
                image_out = output_dir / "imagens_resultado" / relative_path.parent / f"{relative_path.stem}_resultado.jpg"
                image_out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(image_out), annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])

            if args.save_masks:
                relative_path = Path(relative_image)
                mask_out = output_dir / "mascaras" / relative_path.parent / f"{relative_path.stem}_mascara.png"
                mask_out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(mask_out), mask)

            if index == 1 or index % 50 == 0 or index == len(images):
                print(f"[PROGRESSO] {index}/{len(images)} imagens processadas")

    total_wall_s = time.perf_counter() - total_start
    total_cpu_s = time.process_time() - total_cpu_start
    summary = write_summary(
        output_dir, rows, total_wall_s, total_cpu_s, max_rss_mb,
        args.iou, args.threads
    )

    if failed_images:
        (output_dir / "imagens_com_erro.txt").write_text(
            "\n".join(failed_images) + "\n", encoding="utf-8"
        )

    print("\n[CONCLUÍDO]")
    print(f"Resultados: {output_dir}")
    print(f"Imagens processadas: {summary['imagens_processadas']}")
    print(f"Tempo total: {total_wall_s:.2f} s | CPU acumulada: {total_cpu_s:.2f} s")
    print(f"Memória RSS máxima observada: {max_rss_mb:.2f} MB")
    print(f"CSV: {csv_path}")
    print(f"Resumo: {output_dir / 'resumo.txt'}")
    if not any(row["tem_anotacao"] for row in rows):
        print(
            "[AVISO] Nenhum XML foi associado às imagens. As detecções foram salvas, "
            "mas não foi possível calcular precisão/recall/F1. Confira a estrutura dos XMLs."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
