# core/workers/ocr/text_refiner.py
from typing import Dict, Any, Optional, List, Tuple
from domain.data_formatter import DataFormatter
from core.contracts.abstract_worker import OCRAbstractWorker
from core.workers.ocr.text_cleaner import TextCleaner
from core.workers.ocr.fragmenter import Fragmenter
from core.workers.ocr.text_corrector import TextCorrector
from services.output_service import save_text_debug
from utils.text_utils import classify_token, get_cuants, contains_quantitative, find_key_data, find_umd, contains_umd
from domain.class_models import SemantiClass, KeyField
import logging
import time

logger = logging.getLogger(__name__)

class Refiner(OCRAbstractWorker):
    """Orquesta un ciclo de refinamiento de texto post-OCR con clasificación selectiva optimizada"""
    __slots__ = (
        "cleaner",
        "fragmenter",
        "corrector",
        "output",
        "seman_clas_log",
        "refined_text",
        "semantic_types_log",
        "num_passes",
        "time_worker_log"
    )
    def __init__(self, config: Dict[str, Any], project_root: str, cleaner: Optional[TextCleaner] = None, corrector: Optional[TextCorrector] = None, fragmenter: Optional[Fragmenter] = None):
        super().__init__(config, project_root)
        worker_config = config.get("text_refine", {})
        self.cleaner = cleaner
        self.fragmenter = fragmenter
        self.corrector = corrector
        self.output = config.get("cleanned_text")

        self.seman_clas_log = config.get("text_class")
        self.refined_text = config.get("text_refined")
        self.time_worker_log = config.get("time_worker_log")
        self.semantic_types_log = config["semantic_types_log"]
        self.num_passes = worker_config.get("num_passes")

    def transcribe(self, context: Dict[str, Any], manager: DataFormatter) -> bool:
        """Ejecuta el ciclo de refinamiento con clasificación selectiva."""
        try:
            t0 = time.perf_counter()

            self.get_early_data(manager)
            self.preprocess_text(manager)
            self.classify_strings(manager)

            for _ in range(self.num_passes):
                if self.cleaner:
                    time_cleanner = time.perf_counter()
                    if not self.cleaner.transcribe(context, manager):
                        return False

                    if self.time_worker_log:
                        logger.info(f"'{self.cleaner.__class__.__name__}' completado en: {time.perf_counter() - time_cleanner:.6f}'s")

                    if not self.classify_strings(manager):
                        return False

                if self.corrector:
                    time_corrector = time.perf_counter()
                    if not self.corrector.transcribe(context, manager):
                        return False

                    if self.time_worker_log:
                        logger.info(f"'{self.corrector.__class__.__name__}' completado en: {time.perf_counter() - time_corrector:.6f}'s")

                    if not self.classify_strings(manager):
                        return False

                if self.fragmenter:
                    time_fragmenter = time.perf_counter()
                    if not self.fragmenter.transcribe(context, manager):
                        return False

                    if self.time_worker_log:
                        logger.info(f"'{self.fragmenter.__class__.__name__}' completado en: {time.perf_counter() - time_fragmenter:.6f}'s")

                    if not self.classify_strings(manager):
                        return False

            if self.seman_clas_log or self.output or self.refined_text:
                logger.info(f"Tiempo de refinado: {time.perf_counter() - t0:.6f}")
                polygons = manager.workflow.polygons if manager.workflow else {}
                if polygons is None:
                    logger.error(f"NO HAY POLÍGONOS DESPUÉS DE REFINAMINTO TEXTUAL")
                    return False

                file_name: str = manager.workflow.image_name if manager.workflow else ""
                poly_output: Dict[int, Any]= {}
                for poly, poly_data in polygons.items():
                    text = poly_data.ocr_text or ""
                    s_clas = poly_data.semantic_clasification

                    if self.seman_clas_log:
                        if any(sc in self.semantic_types_log for sc in s_clas):
                            logger.info(f"{poly}: '{text}', clas: {s_clas} | t_cuant: {poly_data.cuant_chars}")

                    elif self.refined_text:
                        logger.info(f"{poly}: '{text}'")

                    else:
                        poly_output[poly] = {"text": text, "sc": s_clas}
                        save_text_debug(poly_output, file_name)

            return True
        except Exception as e:
            logger.error(f"Error refinando texto: {e}", exc_info=True)
        return False

    def classify_strings(self, manager: DataFormatter) -> bool:
        try:
            if not manager.workflow or not manager.workflow.polygons:
                logger.warning("Semantic Clasificator no tiene polígonos para procesar")
                return False

            polygons = manager.workflow.polygons if manager.workflow else {}

            if not polygons:
                logger.warning("No hay polígonos que clasificar")
                return False

            # Clasificar solo los polígonos seleccionados
            # t0 = time.perf_counter()
            final_results: Dict[int, Tuple[List[int], int]] = {}
            for _, (pid, polygon) in enumerate(polygons.items()):
                s = polygon.ocr_text or ""
                s = s.strip()
                if not s:
                    final_results[pid] = ([SemantiClass.NOISE], 0)
                    # #  logger.info(f"VACIO 1ro: '{s}'")
                    continue

                if polygon.key_field is not None and SemantiClass.UNIQUE in polygon.semantic_clasification:
                    # logger.info(f"Poligono {pid} con {polygon.key_field} keyfield existente, no se clasifica '{polygon.ocr_text or ""}'")
                    final_results[pid] = ([SemantiClass.UNIQUE], 0)
                    continue

                tokens = s.split(" ")

                if len(tokens) == 1:
                    t_class, t_cuant = classify_token(tokens[0])
                    final_results[pid] = ([t_class], t_cuant)
                    continue

                else:
                    token_classes: List[int] = []
                    poly_total_cuant = 0
                    for t in tokens:

                        t_class, t_cuant = classify_token(t)
                        token_classes.append(t_class)
                        poly_total_cuant += t_cuant

                    final_results[pid] = (token_classes, poly_total_cuant)
                    continue

            # logger.warning(f"Tiempo de clasificación: {time.perf_counter() - t0:.6f}'s")
            return manager.update_semantic_clasification(final_results)

        except Exception as e:
            logger.warning(f"Error en el clasificador: {e}", exc_info=True)
            return False

    def get_early_data(self, manager: DataFormatter) -> bool:
        """Asigna key_field sobre texto OCR crudo antes de fragmentar/clasificar. Cada tipo de dato se marca como mucho una vez por documento (orden lectura: poly_index)."""
        if not manager.workflow or not manager.workflow.polygons:
            logger.warning("Semantic Clasificator no tiene polígonos para procesar")
            return False

        polygons = manager.workflow.polygons if manager.workflow else {}
        if not polygons:
            logger.error("No hay polygons para procesar", exc_info=True)
            return False
        # [fecha, rfc, iva] — ya satisfechos en el documento
        state: List[bool] = [False, False, False, False, False, False, False, False]

        for _, (_, pd) in enumerate(polygons.items()):
            kf = pd.key_field
            if kf is None:
                continue
            if KeyField.date_doc.value in kf:
                state[0] = True
            if KeyField.rfc_prov.value in kf:
                state[1] = True
            if KeyField.monto_iva.value in kf:
                state[2] = True
            if KeyField.telefonop.value in kf:
                state[3] = True
            if KeyField.correop.value in kf:
                state[4] = True
            if SemantiClass.UNIQUE in kf:
                state[5] = True
            if KeyField.direccionp.value in kf:
                state[6] = True

        polygon_updates: Dict[int, List[int]] = {}

        for idx, (poly_id, poly_data) in enumerate(polygons.items()):
            if poly_data.key_field is not None:
                continue

            text = poly_data.ocr_text or ""
            key_field = find_key_data(text, state)

            if key_field is None:
                continue

            polygon_updates[poly_id] = [key_field]

        if polygon_updates:
            return manager.update_key_field(polygon_updates)

        return False

    def preprocess_text(self, manager: DataFormatter) -> bool:
        if not manager.workflow or not manager.workflow.polygons:
            logger.warning("Semantic Clasificator no tiene polígonos para procesar")
            return False

        polygons = manager.workflow.polygons if manager.workflow else {}
        if not polygons:
            logger.error("No hay polygons para procesar")
            return False

        final_polygons: Dict[int, Dict[str, Any]] = {}

        for i, (poly, poly_data) in enumerate(polygons.items()):
            if i != poly:
                raise KeyError("CAUSO DISPATIDAD: PREPROCESAMIENTO")

            text = poly_data.ocr_text or ""
            sc = poly_data.semantic_clasification
            kf = poly_data.key_field
            if not text:
                final_polygons[poly] = {"text": text}
                continue

            if SemantiClass.UNIQUE in sc and kf is not None:
                final_polygons[poly] = {"text": text}
                continue

            elif len(text) < 2:
                final_polygons[poly] = {"text": text}
                continue

            elif text.isalpha():
                final_polygons[poly] = {"text": text}
                continue

            if contains_quantitative(text):
                qtext = get_cuants(text)
                if self.refined_text:
                    logger.info(f"POTENCIAL CUANTS: '{text}' -> '{qtext}'")

                if qtext != text and self.refined_text:
                    logger.info(f"CUANT ENCONTRADO: '{poly}' | Text: '{text}' -> '{set(text.split(" ")).difference(set(qtext.split(" ")))}' → '{qtext}'")
                text = qtext

            if contains_umd(text):
                umd_text = find_umd(text)

                if self.refined_text:
                    logger.info(f"POTENCIAL UMDS: {umd_text != text} -> '{text}'")

                if umd_text != text:
                    if self.refined_text:
                        logger.info(f"UMD ENCONTRADA:'{poly}' | Text: '{text}' -> '{set(text.split(" ")).difference(set(umd_text.split(" ")))}' → '{umd_text}'")
                    final_polygons[poly] = {"text": umd_text}
                    continue

                text = umd_text
                final_polygons[poly] = {"text": text}
                continue
            else:
                final_polygons[poly] = {"text": text}
                continue

        return manager.update_ocr_results(final_polygons)