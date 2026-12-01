# PerfectOCr/core/workers/ocr/fragmenter.py
import dataclasses
import logging
import numpy as np
from typing import Dict, Any, List, Tuple
from domain.data_formatter import DataFormatter
from core.contracts.abstract_worker import OCRAbstractWorker
from utils.math_utils import fragment_geometry_horizontal, fragment_geometry_horizontal_vec
from utils.text_utils import set_ids
from utils.compiled_funcs.compiled_funcs import space_removal, validate_text
from domain.class_models import SemantiClass

logger = logging.getLogger(__name__)

class Fragmenter(OCRAbstractWorker):
    """Fragmenta polígonos basados en señales textuales (espacios) y visuales (blobs)"""
    def __init__(self, config: Dict[str, Any], project_root: str):
        super().__init__(config, project_root)
        self.project_root = project_root
        self.log_output = config.get("text_frag")

    def transcribe(self, context: Dict[str, Any], manager: DataFormatter) -> bool:
        try:
            if not manager.workflow or not manager.workflow.polygons:
                logger.warning("Fragmentador no tiene polígonos para procesar")
                return False

            geometry_ptrs = manager.get_geometry_ptr()
            polygons_in = manager.workflow.polygons

            fragmented_count = 0
            final_polygons: List[Any] = []
            new_fragments: List[List[float]] = []
            idx_nre: List[int] = []
            new_fragments_count = 0
            for i, (poly_id, polygon) in enumerate(polygons_in.items()):
                if i != poly_id:
                    raise KeyError(f"DISPARIDAD: ID: {poly_id}, num: {i}")

                kf = polygon.key_field or None
                sc: List[int]= polygon.semantic_clasification
                if kf is not None and SemantiClass.UNIQUE in sc:
                    # logger.info(f"'{poly_id}' con KEYFIELD '{kf}' no se fragmenta: '{polygon.ocr_text}'")
                    final_polygons.append(polygon)
                    continue

                ocr_text: str = (polygon.ocr_text or "").strip()

                if not ocr_text:
                    continue

                # Si el texto corresponde a una sigla se conserva intacto
                # if is_acronym(ocr_text):
                #     # logger.info(f"{poly_id} no fragmentando sigla detectada: '{ocr_text}'")
                #     final_polygons.append(polygon)
                #     continue

                semantic_frag = len(sc) > SemantiClass.DESCRIPTIVE and any(c > 0 for c in sc)
                if semantic_frag:
                    logger.debug(f"Poligono {poly_id}: '{ocr_text}' se fragmentará")
                    fragments = self.fragment_by_semantic_classification(polygon, geometry_ptrs)

                    fragments_list = self.get_proportions(polygon)
                    if fragments_list:
                        total_fragments = len(fragments_list)
                        new_fragments_count += total_fragments
                        idx_nre.extend([poly_id] * total_fragments)
                        new_fragments.append(fragments_list)

                else:
                    fragments = [polygon]

                # Checar si verdaderamente hubo fragmentación para el conteo
                if len(fragments) > 1:
                    fragmented_count += 1

                # Extender la lista final una sola vez con los fragmentos (o el polígono original si era 1 solo)
                final_polygons.extend(fragments)

            flat_fragments = [proportion for fragments in new_fragments for proportion in fragments]
    
            if new_fragments_count != len(flat_fragments):
                raise IndexError(f"CONTEO EQUIVOCADO:{new_fragments_count}/{len(new_fragments)}")
            
            _, new_polys_clss = manager.get_array_buffer(new_fragments_count, 4, 1, b"int32")
            idx_frag, idx_frag_clss = manager.get_array_buffer(new_fragments_count, 1, 1, b"int32")

            np.copyto(idx_frag_clss.data, idx_nre, 'unsafe')

            bboxes_ptr = manager.get_geometry_ptr()            
            fragment_geometry_horizontal_vec(flat_fragments, idx_frag, new_polys_clss, bboxes_ptr)
            logger.info(f"{np.array2string(new_polys_clss.data)}")

            final_polygons_dict: Dict[int, Any] = {}
            for idx, poly_obj in enumerate(final_polygons):
                new_id = set_ids(idx)
                final_poly_obj = dataclasses.replace(poly_obj, polygon_id=new_id, poly_index=idx)
                final_polygons_dict[idx] = final_poly_obj

            manager.workflow.polygons = final_polygons_dict
            if fragmented_count > 0 and self.log_output:
                logger.info(f"Fragmenter: Se fragmentaron {fragmented_count} resultando en {len(final_polygons_dict)} polígonos totales.")

                poly_debug = manager.workflow.polygons
                for pid, pd in poly_debug.items():
                    text = pd.ocr_text or ""
                    sc = pd.semantic_clasification

                    if not (text.count(" ") + 1) == len(sc):
                        kf = pd.key_field or None
                        if SemantiClass.UNIQUE.value in sc and kf is not None:
                            continue

                        logger.warning(f"{pid} INCONGRUENTE CON SC: TEXTO: '{text}' -> SC {sc}")

            return True
        except Exception as e:
            logger.warning(f"Error fragmentando: {e}", exc_info=True)
        return False

    def fragment_by_semantic_classification(self, polygon: Any, geometry_ptrs: int) -> List[Any]:
        """
        Fragmenta un polígono según su clasificación semántica.
        Regla: agrupa tokens consecutivos del mismo tipo de clasificación.
        - Tokens con cls=1 se agrupan entre sí
        - Tokens con cls=2 se agrupan entre sí
        - Otros valores (3, 4, 5) van cada uno en su propio fragmento
        """
        text = polygon.ocr_text or ""

        if not text:
            return [polygon]

        sc: List[int] = polygon.semantic_clasification

        parts = [p for p in text.split(' ') if p]

        # Verificar alineación
        total_tokens = len(parts)
        total_sc = len(sc)
        if total_tokens != total_sc:
            logger.warning(f"Desalineación en '{text}': {total_tokens} tokens vs {total_sc} clasificaciones. Texto: {parts}, Clas: {sc}")
            return [polygon]

        fragments: List[Tuple[List[str], List[int]]] = []
        current_tokens: List[str] = []
        current_scs: List[int] = []
        current_cls: int | None = None

        for _, (token, cls) in enumerate(zip(parts, sc)):
            if cls in (SemantiClass.DESCRIPTIVE.value, SemantiClass.UMD.value):
                # Si la clase cambia o es la primera, cerrar fragmento anterior
                if current_cls is not None and current_cls != cls:
                    if current_tokens:
                        fragments.append((current_tokens, current_scs))
                    current_tokens = []
                    current_scs = []
                current_cls = cls
                current_tokens.append(token)
                current_scs.append(int(cls))
            else:
                # Cerrar fragmento anterior si existe
                if current_tokens:
                    fragments.append((current_tokens, current_scs))
                    current_tokens = []
                    current_scs = []
                    current_cls = None
                # Cada otro valor va en su propio fragmento
                fragments.append(([token], [cls]))

        # Cerrar último fragmento si quedó pendiente
        if current_tokens:
            fragments.append((current_tokens, current_scs))

        # Si solo hay un fragmento, no hace falta dividir
        total_fragments = len(fragments)
        if total_fragments <= 1:
            return [polygon]

        # Longitud en caracteres de cada fragmento (para proporción)
        frag_char_lengths = [sum(len(t) for t in frag_tokens) for frag_tokens, _ in fragments]
        total_chars = sum(frag_char_lengths)

        if total_chars == 0:
            return [polygon]

        new_polys: List[Any] = []
        proportions = [float(frag_len) / float(total_chars) for frag_len in frag_char_lengths]
        if len(proportions) < 2:
            return [polygon]
        
        idx = polygon.poly_index
        # logger.info(f"id: {idx}: fragments= {total_fragments}, proportions: {proportions}")
        # return proportions
    
        geom_parts = fragment_geometry_horizontal(idx, geometry_ptrs, num_fragments=total_fragments, proportions=proportions)
        if not geom_parts:
            return [polygon]

        for (frag_tokens, frag_scs), geom_part in zip(fragments, geom_parts):
            frag_text = space_removal(' '.join(frag_tokens))

            if not validate_text(frag_text):
                continue

            new_poly = dataclasses.replace(
                polygon,
                ocr_text=frag_text,
                semantic_clasification=frag_scs
            )
            new_polys.append(new_poly)

        if self.log_output:
            logger.warning(f"'{polygon.polygon_id}' Fragmentado en '{len([p.ocr_text for p in new_polys])}':\n"f"Text: {[text]} -> {[[p.ocr_text] for p in new_polys]} |\n"f" SC: {sc} -> {[p.semantic_clasification for p in new_polys]}")
        return new_polys

    def get_proportions(self, polygon: Any) -> List[float]:
        text = polygon.ocr_text or ""

        if not text:
            return []

        sc: List[int] = polygon.semantic_clasification

        parts = [p for p in text.split(' ') if p]

        fragments: List[Tuple[List[str], List[int]]] = []
        current_tokens: List[str] = []
        current_scs: List[int] = []
        current_cls: int | None = None

        for _, (token, cls) in enumerate(zip(parts, sc)):
            if cls in (SemantiClass.DESCRIPTIVE.value, SemantiClass.UMD.value):
                # Si la clase cambia o es la primera, cerrar fragmento anterior
                if current_cls is not None and current_cls != cls:
                    if current_tokens:
                        fragments.append((current_tokens, current_scs))
                    current_tokens = []
                    current_scs = []
                current_cls = cls
                current_tokens.append(token)
                current_scs.append(int(cls))
            else:
                # Cerrar fragmento anterior si existe
                if current_tokens:
                    fragments.append((current_tokens, current_scs))
                    current_tokens = []
                    current_scs = []
                    current_cls = None
                # Cada otro valor va en su propio fragmento
                fragments.append(([token], [cls]))

        # Cerrar último fragmento si quedó pendiente
        if current_tokens:
            fragments.append((current_tokens, current_scs))

        total_fragments = len(fragments)
        if total_fragments <= 1:
            return []
        
        frag_char_lengths = [sum(len(t) for t in frag_tokens) for frag_tokens, _ in fragments]
        total_chars = sum(frag_char_lengths)
        return [float(frag_len) / float(total_chars) for frag_len in frag_char_lengths]