from __future__ import annotations

from collections import OrderedDict
import ctypes
import functools
import logging
import math
import os
import pickle
import struct

import dxtbx.flumpy as flumpy
import libtbx
import numpy as np
import torch
import dials.algorithms.integration.integrator as _dials_integrator
import dials.algorithms.integration.processor as _dials_processor
from dials_gpu.integration import _shoebox_pack_ext
from dials_gpu.spot_finding.finder import (
    _HDF5_GPU_VOLUME_CACHE,
    _dtype_to_bshuf_code,
    _get_bshuf_pool,
    _get_cbf_batch_reader,
    _hdf5_frame_layout,
    _try_load_hdf5_raw_volume_gpu,
    _try_read_hdf5_slab_frames_into,
)
from dials_gpu.spot_finding.threshold import get_default_device
from dials.algorithms.integration.integrator import (
    Executor,
    FrameSlicedIntegratorExecutor,
    Integrator,
    Integrator2D,
    Integrator3D,
    Integrator3DThreaded,
    IntegratorExecutor,
    IntegratorFlat3D,
    IntegratorSingle2D,
    IntegratorStills,
    MaskCode,
    Parameters,
    ProfileModellerExecutor,
    ProfileValidatorExecutor,
    _finalize,
    _finalize_stills,
    _initialize_rotation,
    _initialize_stills,
    generate_phil_scope,
    phil_scope,
)
from dials.algorithms.integration.processor import (
    Processor2D,
    Processor3D,
    ProcessorFlat3D,
    ProcessorSingle2D,
    ProcessorStills,
    build_processor,
)

# Ensure compatibility if C++ extension binary in conda_base was built with 2-arg shoebox_memory / 4-arg max_memory_needed
_orig_max_memory_needed = _dials_integrator.max_memory_needed
if not getattr(_orig_max_memory_needed, "_is_compat_wrapped", False):

    def _compat_max_memory_needed(
        reflections, frame0, frame1, flatten, bytes_per_reflection=0
    ):
        try:
            return _orig_max_memory_needed(
                reflections, frame0, frame1, flatten, bytes_per_reflection
            )
        except Exception:
            return (
                _orig_max_memory_needed(reflections, frame0, frame1, flatten)
                + len(reflections) * bytes_per_reflection
            )

    _compat_max_memory_needed._is_compat_wrapped = True
    _dials_integrator.max_memory_needed = _compat_max_memory_needed

_orig_shoebox_memory = _dials_processor.JobList.shoebox_memory
if not getattr(_orig_shoebox_memory, "_is_compat_wrapped", False):

    def _compat_shoebox_memory(
        self, reflections, flatten=False, bytes_per_reflection=0
    ):
        try:
            return _orig_shoebox_memory(
                self, reflections, flatten, bytes_per_reflection
            )
        except Exception:
            return _orig_shoebox_memory(self, reflections, flatten)

    _compat_shoebox_memory._is_compat_wrapped = True
    _dials_processor.JobList.shoebox_memory = _compat_shoebox_memory
from dials.array_family import flex
from dials.util import Sorry

from dials_gpu.integration.background import (
    AutoBackgroundGPU,
    GLMBackgroundGPU,
    NullBackgroundGPU,
    SimpleBackgroundGPU,
)
from dials_gpu.integration.centroid import SimpleCentroidGPU, compute_centroid_gpu
from dials_gpu.integration.fit import compute_corrections_gpu
from dials_gpu.integration.profile import (
    compute_d_gpu,
    compute_zeta_gpu,
)
from dials_gpu.integration.summation import compute_summed_intensity_gpu

logger = logging.getLogger(__name__)


def _get_background_cls_gpu(alg: str):
    if alg == "glm":
        return GLMBackgroundGPU
    if alg == "simple":
        return SimpleBackgroundGPU
    if alg == "null":
        return NullBackgroundGPU
    if alg in ("auto", "Auto", libtbx.Auto):
        return AutoBackgroundGPU
    from dials.extensions import Background

    return Background.load(alg)


def _get_centroid_cls_gpu(alg: str):
    if alg == "simple":
        return SimpleCentroidGPU
    from dials.extensions import Centroid

    return Centroid.load(alg)


_DEFERRED_SINGLE_PASS_FITTERS = {}


def _parallel_fit_reflections(fitter, reflections):
    """
    OpenMP parallel GaussianRS profile fitting on single-experiment reflection tables,
    passing individual flex columns to avoid flex_table Boost ABI differences.
    """
    if len(reflections) == 0:
        return flex.bool()
    ctx = _DEFERRED_SINGLE_PASS_FITTERS.get(id(fitter))
    if ctx is not None and ctx.get("circular_prof_range") is not None:
        prof_begin, prof_end = ctx["circular_prof_range"]
        n_r = len(reflections)
        val = flex.double(n_r, 0.0)
        var = flex.double(n_r, -1.0)
        cor = flex.double(n_r, 0.0)
        flags = reflections["flags"]
        success = _shoebox_pack_ext.parallel_model_and_fit_circular_slab(
            fitter,
            prof_begin,
            prof_end,
            reflections["shoebox"],
            reflections["partiality"],
            reflections["s1"],
            reflections["xyzcal.px"],
            reflections["xyzcal.mm"],
            flags,
            val,
            var,
            cor,
        )
        reflections["intensity.prf.value"] = val
        reflections["intensity.prf.variance"] = var
        reflections["profile.correlation"] = cor
        reflections["flags"] = flags
        reflections.set_flags(
            ~success, reflections.flags.failed_during_profile_fitting
        )
        return success
    if (
        ctx is not None
        and ctx.get("cache_id") is not None
        and ctx.get("active_slab_ind") is not None
    ):
        flags = reflections["flags"]
        _shoebox_pack_ext.parallel_transform_and_model_slab(
            fitter,
            ctx["cache_id"],
            ctx["active_slab_ind"],
            reflections["shoebox"],
            reflections["partiality"],
            reflections["s1"],
            reflections["xyzcal.px"],
            reflections["xyzcal.mm"],
            flags,
        )
        reflections["flags"] = flags
        return None
    try:
        if len(fitter) == 1:
            n_r = len(reflections)
            val = flex.double(n_r, 0.0)
            var = flex.double(n_r, -1.0)
            cor = flex.double(n_r, 0.0)
            flags = reflections["flags"]
            success = _shoebox_pack_ext.parallel_fit_multi(
                fitter,
                reflections["shoebox"],
                reflections["s1"],
                reflections["xyzcal.px"],
                reflections["xyzcal.mm"],
                flags,
                val,
                var,
                cor,
            )
            reflections["intensity.prf.value"] = val
            reflections["intensity.prf.variance"] = var
            reflections["profile.correlation"] = cor
            reflections["flags"] = flags
            reflections.set_flags(
                ~success, reflections.flags.failed_during_profile_fitting
            )
            return success
    except Exception:
        pass
    return reflections.compute_fitted_intensity(fitter)


def _parallel_model_reflections(fitter, reflections):
    """
    OpenMP parallel GaussianRS profile modelling on single-experiment reflection tables.
    """
    if len(reflections) == 0:
        return
    try:
        if len(fitter) == 1:
            flags = reflections["flags"]
            _shoebox_pack_ext.parallel_model_multi(
                fitter,
                reflections["shoebox"],
                reflections["partiality"],
                reflections["s1"],
                reflections["xyzcal.px"],
                reflections["xyzcal.mm"],
                flags,
            )
            reflections["flags"] = flags
            return
    except Exception:
        pass
    fitter.model(reflections)


def _check_overloads_fast(reflections, experiments):
    if len(reflections) == 0:
        return
    try:
        if len(experiments) == 1 and len(experiments[0].detector) == 1:
            sat = float(experiments[0].detector[0].get_trusted_range()[1])
            flags = reflections["flags"]
            _shoebox_pack_ext.parallel_check_overloads_single_panel(
                reflections["shoebox"], flags, sat
            )
            reflections["flags"] = flags
            return
    except Exception:
        pass
    reflections.is_overloaded(experiments)


def _compute_mask_fast(reflections, experiments):
    if len(reflections) == 0:
        return
    try:
        if len(experiments) == 1:
            expt = experiments[0]
            prof = expt.profile
            if (
                hasattr(prof, "_n_sigma")
                and hasattr(prof, "_sigma_b")
                and hasattr(prof, "_sigma_m")
            ):
                if (
                    isinstance(prof._sigma_b, (int, float))
                    and isinstance(prof._sigma_m, (int, float))
                    and expt.goniometer is not None
                    and expt.scan is not None
                    and not expt.scan.is_still()
                ):
                    delta_b = float(prof._n_sigma * prof._sigma_b)
                    _shoebox_pack_ext.parallel_compute_mask_3d_fast(
                        expt.beam,
                        expt.detector,
                        expt.goniometer,
                        expt.scan,
                        delta_b,
                        reflections["shoebox"],
                        reflections["s1"],
                        reflections["xyzcal.px"],
                        reflections["panel"],
                    )
                    return
                from dials.algorithms.profile_model.gaussian_rs import MaskCalculator

                delta_b = prof._n_sigma * prof._sigma_b
                delta_m = prof._n_sigma * prof._sigma_m
                calc = MaskCalculator(
                    expt.crystal,
                    expt.beam,
                    expt.detector,
                    expt.goniometer,
                    expt.scan,
                    delta_b,
                    delta_m,
                )
                _shoebox_pack_ext.parallel_compute_mask_vec3(
                    calc,
                    reflections["shoebox"],
                    reflections["s1"],
                    reflections["xyzcal.px"],
                    reflections["panel"],
                )
                return
    except Exception:
        pass
    reflections.compute_mask(experiments)


def _compute_bbox_fast(reflections, experiments, sigma_b_multiplier=2.0):
    if len(reflections) == 0:
        reflections["bbox"] = flex.int6()
        return reflections["bbox"]
    try:
        if len(experiments) == 1:
            expt = experiments[0]
            prof = expt.profile
            if (
                hasattr(prof, "_n_sigma")
                and hasattr(prof, "_sigma_b")
                and hasattr(prof, "_sigma_m")
                and isinstance(prof._sigma_b, (int, float))
                and isinstance(prof._sigma_m, (int, float))
                and expt.goniometer is not None
                and expt.scan is not None
                and not expt.scan.is_still()
            ):
                delta_b = float(prof._n_sigma * prof._sigma_b * sigma_b_multiplier)
                delta_m = float(prof._n_sigma * prof._sigma_m)
                reflections["bbox"] = _shoebox_pack_ext.parallel_compute_bbox_3d_fast(
                    expt.beam,
                    expt.detector,
                    expt.goniometer,
                    expt.scan,
                    delta_b,
                    delta_m,
                    reflections["s1"],
                    reflections["xyzcal.px"],
                    reflections["panel"],
                )
                return reflections["bbox"]
            reflections["bbox"] = prof.compute_bbox(
                reflections,
                expt.crystal,
                expt.beam,
                expt.detector,
                expt.goniometer,
                expt.scan,
                sigma_b_multiplier=sigma_b_multiplier,
            )
            return reflections["bbox"]
    except Exception:
        pass
    return reflections.compute_bbox(
        experiments, sigma_b_multiplier=sigma_b_multiplier
    )


class ProfileModellerExecutorGPU(ProfileModellerExecutor):
    """
    GPU-accelerated ProfileModellerExecutor that uses GPU background
    and summation integration before accumulating reference profiles.
    """

    def process(self, frame, reflections):
        _check_overloads_fast(reflections, self.experiments)
        _compute_mask_fast(reflections, self.experiments)
        reflections.compute_background(self.experiments)
        compute_summed_intensity_gpu(reflections)
        if hasattr(self.profile_fitter, "modellers"):
            if "profile.index" not in reflections:
                _parallel_model_reflections(
                    self.profile_fitter.modellers[0], reflections
                )
            else:
                for i, modeller in enumerate(self.profile_fitter.modellers):
                    mask = reflections["profile.index"] != i
                    indices = flex.size_t(range(len(mask))).select(mask)
                    if len(indices) > 0:
                        subsample = reflections.select(indices)
                        _parallel_model_reflections(modeller, subsample)
                        reflections.set_selected(indices, subsample)
        else:
            _parallel_model_reflections(self.profile_fitter, reflections)


class ProfileValidatorExecutorGPU(ProfileValidatorExecutor):
    """
    GPU-accelerated ProfileValidatorExecutor that uses GPU background,
    centroid, and summation integration before validating reference profiles.
    """

    def process(self, frame, reflections):
        _check_overloads_fast(reflections, self.experiments)
        _compute_mask_fast(reflections, self.experiments)
        reflections.compute_background(self.experiments)
        compute_centroid_gpu(reflections, self.experiments)
        compute_summed_intensity_gpu(reflections)
        if hasattr(self.profile_fitter, "modellers"):
            results = []
            for i, modeller in enumerate(self.profile_fitter.modellers):
                mask = reflections["profile.index"] != i
                indices = flex.size_t(range(len(mask))).select(mask)
                if len(indices) > 0:
                    subsample = reflections.select(indices)
                    _parallel_fit_reflections(modeller, subsample)
                    reflections.set_selected(indices, subsample)
                    results.append(flex.mean(subsample["profile.correlation"]))
                else:
                    results.append(None)
            self.results = results
        else:
            self.results = self.profile_fitter.validate(reflections)


class IntegratorExecutorGPU(IntegratorExecutor):
    """
    GPU-accelerated IntegratorExecutor that executes background modelling,
    centroiding, summation integration, and profile fitting on the GPU.
    """

    def process(self, frame, reflections):
        _check_overloads_fast(reflections, self.experiments)
        _compute_mask_fast(reflections, self.experiments)

        sbox = reflections["shoebox"]
        n_r = len(reflections)
        nvalfg = flex.int(n_r, 0)
        flags = reflections["flags"]
        _shoebox_pack_ext.parallel_pre_background_mask_flags(
            sbox, flags, float(self.valid_foreground_threshold), nvalfg
        )
        reflections["flags"] = flags

        # Compute background on GPU (via flex.reflection_table.background_algorithm)
        reflections.compute_background(self.experiments)
        # Compute centroid on GPU
        compute_centroid_gpu(reflections, self.experiments)
        # Compute summed intensity on GPU
        compute_summed_intensity_gpu(reflections)

        if self.profile_fitter:
            _parallel_fit_reflections(self.profile_fitter, reflections)

        nvalid = flex.int(n_r, 0)
        nbg = flex.int(n_r, 0)
        nbg_used = flex.int(n_r, 0)
        _shoebox_pack_ext.parallel_post_mask_counts(sbox, nvalid, nbg, nbg_used)
        reflections["num_pixels.valid"] = nvalid
        reflections["num_pixels.background"] = nbg
        reflections["num_pixels.background_used"] = nbg_used
        reflections["num_pixels.foreground"] = nvalfg


class FrameSlicedIntegratorExecutorGPU(FrameSlicedIntegratorExecutor):
    """
    GPU-accelerated FrameSlicedIntegratorExecutor that runs GPU integration
    and attaches per-frame shoebox results (`FrameSlicedShoebox`).
    """

    def process(self, frame, reflections):
        IntegratorExecutorGPU.process(self, frame, reflections)

        ids = reflections["id"]
        columns = (
            reflections["shoebox"],
            reflections["miller_index"],
            reflections["xyzcal.mm"].parts()[2],
            reflections["zeta"],
            reflections["xyzcal.px"].parts()[2],
        )
        first_id, last_id = flex.min(ids), flex.max(ids)
        if first_id == last_id:
            sliced = self._slice_shoeboxes(*columns, first_id)
        else:
            sliced = flex.frame_sliced_shoebox(len(reflections))
            for expt_id in range(first_id, last_id + 1):
                sel = ids == expt_id
                if sel.count(True) == 0:
                    continue
                sliced.set_selected(
                    sel,
                    self._slice_shoeboxes(
                        *(column.select(sel) for column in columns), expt_id
                    ),
                )
        reflections["frame_sliced_shoebox"] = sliced


def _initialize_rotation_gpu(experiments, params, reflections):
    """
    GPU-accelerated initialization for oscillation data.
    Matches `_initialize_rotation` in `dials.algorithms.integration.integrator`.
    """
    if len(experiments) == 1:
        reflections["zeta"] = compute_zeta_gpu(experiments[0], reflections["s1"])
    else:
        reflections.compute_zeta_multi(experiments)
    reflections["d"] = compute_d_gpu(experiments, reflections)
    if (
        "bbox" not in reflections
        or getattr(reflections, "_bbox_precomputed_sigma_b_mult", None)
        != float(params.profile.sigma_b_multiplier)
    ):
        _compute_bbox_fast(
            reflections,
            experiments,
            sigma_b_multiplier=params.profile.sigma_b_multiplier,
        )

    mask = flex.abs(reflections["zeta"]) < params.filter.min_zeta
    reflections.set_flags(mask, reflections.flags.dont_integrate)

    if params.filter.powder_filter is not None:
        mask = params.filter.powder_filter(reflections["d"])
        reflections.set_flags(mask, reflections.flags.in_powder_ring)


def _initialize_stills_gpu(experiments, params, reflections):
    """
    GPU-accelerated initialization for stills data.
    Matches `_initialize_stills` in `dials.algorithms.integration.integrator`.
    """
    reflections["d"] = compute_d_gpu(experiments, reflections)
    if (
        "bbox" not in reflections
        or getattr(reflections, "_bbox_precomputed_sigma_b_mult", None)
        != float(params.profile.sigma_b_multiplier)
    ):
        _compute_bbox_fast(
            reflections,
            experiments,
            sigma_b_multiplier=params.profile.sigma_b_multiplier,
        )

    z0, z1 = reflections["bbox"].parts()[4:6]
    assert (z1 - z0).all_eq(1), "bbox is invalid"

    if params.filter.powder_filter is not None:
        mask = params.filter.powder_filter(reflections["d"])
        reflections.set_flags(mask, reflections.flags.in_powder_ring)


def _finalize_rotation_gpu(reflections, experiments, params):
    """
    GPU-accelerated finalization for oscillation data.
    Matches `_finalize_rotation` in `dials.algorithms.integration.integrator`,
    computing LP/QE corrections on GPU.
    """
    reflections, experiments = _finalize(reflections, experiments, params)
    compute_corrections_gpu(reflections, experiments)
    return reflections, experiments


_HOST_VOL_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_HOST_STATIC_MASK_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()


_CBF_NUM_THREADS = min(20, max(2, os.cpu_count() or 8))


def _read_cbf_batch_fast(cbf_fn, paths, dst_ptr: int, n_elems: int) -> bool:
    if cbf_fn is None:
        return False
    B = len(paths)
    if B == 0:
        return True
    try:
        paths_b = [p.encode("utf-8") if isinstance(p, str) else p for p in paths]
        c_paths = (ctypes.c_char_p * B)(*paths_b)
        rc = cbf_fn(c_paths, B, n_elems, dst_ptr, _CBF_NUM_THREADS)
        return rc == 0
    except Exception:
        return False


def _get_multi_panel_raw_canvas_info(detector, path0: str):
    """
    If `detector` is either a single panel or a multi-panel CBF detector whose panels
    tile a single 2D raw image array (via non-overlapping `raw_image_offset`s) with
    identical trusted range, gain, pedestal, and px_mm_strategy, returns `(raw_H, raw_W)`.
    Otherwise returns `None`.
    """
    if len(detector) == 1:
        w, h = detector[0].get_image_size()
        return int(h), int(w)
    if not path0 or not path0.endswith((".cbf", ".cbf.gz")):
        return None
    p0 = detector[0]
    tr0 = tuple(p0.get_trusted_range())
    g0 = float(p0.get_gain())
    ped0 = float(p0.get_pedestal())
    s0_name = p0.get_px_mm_strategy().name()
    max_x = 0
    max_y = 0
    for p in detector:
        if (
            tuple(p.get_trusted_range()) != tr0
            or abs(float(p.get_gain()) - g0) > 1e-7
            or abs(float(p.get_pedestal()) - ped0) > 1e-7
            or p.get_px_mm_strategy().name() != s0_name
        ):
            return None
        ox, oy = p.get_raw_image_offset()
        pw, ph = p.get_image_size()
        if ox < 0 or oy < 0:
            return None
        max_x = max(max_x, int(ox + pw))
        max_y = max(max_y, int(oy + ph))
    try:
        if path0.endswith(".cbf.gz"):
            import gzip

            with gzip.open(path0, "rb") as fp:
                hdr = fp.read(8192).decode("latin1", errors="ignore")
        else:
            with open(path0, "rb") as fp:
                hdr = fp.read(8192).decode("latin1", errors="ignore")
        m_fast = re.search(r"X-Binary-Size-Fastest-Dimension:\s*(\d+)", hdr)
        m_slow = re.search(r"X-Binary-Size-Second-Dimension:\s*(\d+)", hdr)
        if m_fast and m_slow:
            raw_w = int(m_fast.group(1))
            raw_h = int(m_slow.group(1))
            if raw_w >= max_x and raw_h >= max_y:
                return raw_h, raw_w
    except Exception:
        pass
    return None


def _get_static_mask_and_trusted_range_cpu(imageset, path, lookup_mask, raw_hw=None):
    detector = imageset.get_detector()
    panel0 = detector[0]
    if raw_hw is not None:
        H, W = raw_hw
    else:
        W, H = panel0.get_image_size()
    ext_mask_data = imageset.external_lookup.mask.data
    has_ext_mask = not ext_mask_data.empty()
    mask_key = (path, len(detector), H, W, has_ext_mask)
    base_mask = _HOST_STATIC_MASK_CACHE.get(mask_key)
    if base_mask is not None:
        _HOST_STATIC_MASK_CACHE.move_to_end(mask_key)
    elif len(detector) == 1:
        base_mask = np.ascontiguousarray(
            flumpy.to_numpy(panel0.get_untrusted_rectangle_mask()).view(np.uint8)
        )
        if has_ext_mask:
            em = np.ascontiguousarray(
                flumpy.to_numpy(ext_mask_data[0].data()).view(np.uint8)
            )
            base_mask = base_mask & em
        if len(_HOST_STATIC_MASK_CACHE) >= 16:
            _HOST_STATIC_MASK_CACHE.popitem(last=False)
        _HOST_STATIC_MASK_CACHE[mask_key] = base_mask
    else:
        base_mask = np.zeros((H, W), dtype=np.uint8)
        for i_p, p in enumerate(detector):
            ox, oy = p.get_raw_image_offset()
            pw, ph = p.get_image_size()
            pm = np.ascontiguousarray(
                flumpy.to_numpy(p.get_untrusted_rectangle_mask()).view(np.uint8)
            )
            if has_ext_mask:
                em = np.ascontiguousarray(
                    flumpy.to_numpy(ext_mask_data[i_p].data()).view(np.uint8)
                )
                pm = pm & em
            base_mask[oy : oy + ph, ox : ox + pw] = pm
        if len(_HOST_STATIC_MASK_CACHE) >= 16:
            _HOST_STATIC_MASK_CACHE.popitem(last=False)
        _HOST_STATIC_MASK_CACHE[mask_key] = base_mask

    if lookup_mask is not None:
        assert len(lookup_mask) == len(detector), f"Mask/Image are incorrect size {len(detector)} {len(lookup_mask)}"
        if len(detector) == 1:
            lm = np.ascontiguousarray(flumpy.to_numpy(lookup_mask[0]).view(np.uint8))
            static_mask = np.ascontiguousarray(base_mask & lm)
        else:
            static_mask = base_mask.copy()
            for i_p, p in enumerate(detector):
                ox, oy = p.get_raw_image_offset()
                pw, ph = p.get_image_size()
                lm = np.ascontiguousarray(flumpy.to_numpy(lookup_mask[i_p]).view(np.uint8))
                static_mask[oy : oy + ph, ox : ox + pw] &= lm
    else:
        static_mask = base_mask

    tr0, tr1 = panel0.get_trusted_range()
    tr_min = int(math.ceil(tr0))
    tr_max = int(math.floor(tr1))
    return static_mask, tr_min, tr_max, H, W


def _try_get_hdf5_volume_and_mask_cpu(imageset, lookup_mask, cache_host_vol: bool = True):
    """
    Fast path for single-panel HDF5/NeXus or CBF sweeps:
    returns `(vol_np, static_mask_np, tr_min, tr_max, H, W)` where `vol_np` is a
    contiguous `(B, H, W)` int32 numpy array and `static_mask_np` is a contiguous
    `(H, W)` uint8 numpy array.
    """
    detector = imageset.get_detector()
    if len(detector) != 1 or imageset.has_dynamic_mask():
        return None
    if (
        not imageset.external_lookup.pedestal.data.empty()
        or not imageset.external_lookup.gain.data.empty()
    ):
        return None
    try:
        path = imageset.get_path(0)
        indices = tuple(imageset.indices())
    except Exception:
        return None
    if not path or len(indices) == 0 or len(indices) > 64:
        return None
    is_hdf5 = path.endswith((".nxs", ".h5", ".hdf5"))
    is_cbf = path.endswith((".cbf", ".cbf.gz"))
    if not (is_hdf5 or is_cbf):
        return None
    B = len(indices)
    z0 = int(indices[0])
    vol_key = (path, z0, B)
    vol_np = _HOST_VOL_CACHE.get(vol_key)
    if vol_np is not None:
        _HOST_VOL_CACHE.move_to_end(vol_key)
    elif is_hdf5:
        vol_t = _try_load_hdf5_raw_volume_gpu(imageset, torch.device("cpu"))
        if vol_t is None or vol_t.dtype != torch.int32:
            return None
        vol_np = vol_t.numpy()
    else:
        try:
            cbf_ext = _get_cbf_batch_reader()
            panel = detector[0]
            W, H = panel.get_image_size()
            paths = [imageset.get_path(i) for i in range(B)]
            if cbf_ext is not None and all(p and p.endswith((".cbf", ".cbf.gz")) for p in paths):
                vol_np = np.empty((B, H, W), dtype=np.int32)
                ok = _read_cbf_batch_fast(cbf_ext, paths, int(vol_np.ctypes.data), H * W)
                if not ok:
                    return None
            else:
                frames = [flumpy.to_numpy(imageset.get_raw_data(i)[0]) for i in range(B)]
                if frames[0].dtype != np.int32:
                    return None
                vol_np = np.stack(frames, axis=0)
            if cache_host_vol:
                if len(_HOST_VOL_CACHE) >= 8:
                    _HOST_VOL_CACHE.popitem(last=False)
                _HOST_VOL_CACHE[vol_key] = vol_np
        except Exception:
            return None

    static_mask, tr_min, tr_max, H, W = _get_static_mask_and_trusted_range_cpu(
        imageset, path, lookup_mask
    )
    return vol_np, static_mask, tr_min, tr_max, H, W


def _shift_frames_down(buf, offset, n):
    """buf[:n] = buf[offset : offset + n] for a (frames, H, W) array, one frame per task
    on the decode thread pool (numpy releases the GIL while copying). On a large detector
    the slab overlap is gigabytes per slab, and a single-threaded copy dominated the read
    time. When the ranges overlap (offset < n), copy in blocks of `offset` frames, lowest
    first: each block's sources lie above everything written so far."""
    if n <= 0 or offset <= 0:
        return
    pool = _get_bshuf_pool()

    def _copy(i):
        np.copyto(buf[i], buf[i + offset])

    step = n if offset >= n else offset
    for b0 in range(0, n, step):
        list(pool.map(_copy, range(b0, min(b0 + step, n))))


def _is_supported_batch_file(path0: str, H: int, W: int) -> bool:
    if path0.endswith((".cbf", ".cbf.gz")):
        return True
    if _get_cbf_batch_reader() is None:
        return False
    try:
        with open(path0, "rb") as fp:
            hdr = fp.read(4096)
        if len(hdr) < 512:
            return False
        if hdr[:15] == b"{\nHEADER_BYTES=":
            hdr_text = hdr.decode("latin1", errors="ignore")
            hdr_bytes = int(
                hdr_text.split("\n", 2)[1].split("=", 1)[1].replace(";", "").strip()
            )
            is_le = "BYTE_ORDER=little_endian" in hdr_text
            no_comp = "COMPRESSION=" not in hdr_text or "COMPRESSION=None" in hdr_text
            is_u16 = "Data_type=unsigned short" in hdr_text
            is_i32 = "Data_type=long int" in hdr_text
            if hdr_bytes >= 512 and is_le and no_comp and (is_u16 or is_i32):
                elem_sz = 2 if is_u16 else 4
                return os.path.getsize(path0) >= hdr_bytes + H * W * elem_sz
            return False
        if len(hdr) != 4096 or hdr[:4] != b"II*\x00":
            return False
        rw, rh, rd = struct.unpack("<III", hdr[1104:1116])
        rn, ro, ror, rv = struct.unpack("<IIII", hdr[1136:1152])
        return (
            rw == rh
            and rd in (2, 16)
            and rw == W
            and rh == H
            and (rn, ro, ror, rv) == (1, 0, 0, 0)
        )
    except Exception:
        return False


def _extract_dynamic_shadow_polygons_cpu(imageset, frame0: int, frame1: int, H: int, W: int):
    """
    Precompute dynamic shadow polygons for single-panel sweeps with `imageset.has_dynamic_mask()`.
    Returns `(poly_offs, poly_bboxes, poly_verts)` as contiguous numpy arrays indexed by absolute
    frame index `[0, frame1)`, or `(None, None, None)` if no frame has a shadow polygon, or raises
    ValueError if the dynamic masker cannot be represented as a single non-inverted polygon per frame.
    """
    if not imageset.has_dynamic_mask():
        return None, None, None
    masker = imageset.masker() if hasattr(imageset, "masker") else None
    if masker is None or not hasattr(masker, "project_extrema"):
        raise ValueError("Unsupported dynamic masker")
    # Check if masker has invert_mask=True by inspecting getinitargs or testing one frame
    detector = imageset.get_detector()
    scan = imageset.get_scan()
    if scan is None or len(detector) != 1:
        raise ValueError("Unsupported scan or multi-panel dynamic mask")
    img_start = scan.get_image_range()[0]
    arr_start = scan.get_array_range()[0]

    poly_offs = np.zeros(frame1 + 1, dtype=np.int32)
    poly_bboxes = np.zeros((frame1, 4), dtype=np.int32)
    verts_list = []
    cur_off = 0
    any_poly = False
    checked_invert = False

    for f_abs in range(frame0, frame1):
        img_idx = (f_abs - arr_start) + img_start
        angle = scan.get_angle_from_image_index(img_idx, deg=True)
        ext = masker.project_extrema(detector, angle)
        if not checked_invert and (len(ext) == 0 or len(ext[0]) == 0):
            # When project_extrema is empty, non-inverted get_mask returns all-True
            m0 = masker.get_mask(detector, angle)
            if len(m0) > 0 and len(m0[0]) > 0 and not m0[0][0]:
                raise ValueError("Inverted dynamic mask not supported in polygon fast path")
            checked_invert = True
        if len(ext) > 0 and len(ext[0]) >= 3:
            pts = np.ascontiguousarray(flumpy.to_numpy(ext[0]), dtype=np.float64)
            x0 = max(0, int(math.floor(float(pts[:, 0].min()))))
            y0 = max(0, int(math.floor(float(pts[:, 1].min()))))
            x1 = min(W, int(math.floor(float(pts[:, 0].max()))) + 1)
            y1 = min(H, int(math.floor(float(pts[:, 1].max()))) + 1)
            if x0 < x1 and y0 < y1:
                poly_bboxes[f_abs, 0] = x0
                poly_bboxes[f_abs, 1] = x1
                poly_bboxes[f_abs, 2] = y0
                poly_bboxes[f_abs, 3] = y1
                verts_list.append(pts)
                cur_off += len(pts)
                any_poly = True
        poly_offs[f_abs + 1] = cur_off

    if not any_poly:
        return None, None, None
    poly_verts = np.ascontiguousarray(np.vstack(verts_list), dtype=np.float64)
    return poly_offs, poly_bboxes, poly_verts


def _try_run_slabbed_volume_integration(
    task_self, imageset, frame0, frame1, time_fn, slab_chunk_cache=None
):
    """
    Fast multi-threaded slabbed volume extraction + GPU integration for large sweeps
    (> 64 frames) on single-panel static-mask HDF5/NeXus or CBF/CBF.GZ detectors.
    Streams frames in overlapping slabs so each frame in [frame0, frame1) is decoded
    from disk only ONCE per pass using OpenMP/multi-threaded C++ readers, extracts
    shoeboxes in parallel in C++, and batches GPU background + summation + profile
    fitting per slab.
    """
    if task_self.params.debug.output:
        return None
    detector = imageset.get_detector()
    if len(detector) != 1:
        return None
    if (
        not imageset.external_lookup.pedestal.data.empty()
        or not imageset.external_lookup.gain.data.empty()
    ):
        return None
    try:
        path0 = imageset.get_path(0)
        n_frames = len(imageset)
    except Exception:
        return None
    if not path0 or n_frames <= 64 or (frame1 - frame0) != n_frames:
        return None
    panel0_size = detector[0].get_image_size()
    is_hdf5 = path0.endswith((".nxs", ".h5", ".hdf5"))
    is_cbf = (not is_hdf5) and _is_supported_batch_file(
        path0, int(panel0_size[1]), int(panel0_size[0])
    )
    if not (is_hdf5 or is_cbf):
        return None

    cbf_ext = _get_cbf_batch_reader() if is_cbf else None
    cbf_paths = None
    if is_cbf:
        try:
            cbf_paths = [imageset.get_path(i) for i in range(n_frames)]
            if not all(cbf_paths):
                cbf_ext = None
        except Exception:
            cbf_ext = None

    static_mask_np, tr_min, tr_max, H, W = _get_static_mask_and_trusted_range_cpu(
        imageset, path0, task_self.params.lookup.mask
    )
    try:
        poly_offs, poly_bboxes, poly_verts = _extract_dynamic_shadow_polygons_cpu(
            imageset, frame0, frame1, H, W
        )
    except Exception:
        return None
    poly_offs_ptr = int(poly_offs.ctypes.data) if poly_offs is not None else 0
    poly_bboxes_ptr = int(poly_bboxes.ctypes.data) if poly_bboxes is not None else 0
    poly_verts_ptr = int(poly_verts.ctypes.data) if poly_verts is not None else 0
    rejected_arr = np.array(
        [1 if imageset.is_marked_for_rejection(i) else 0 for i in range(n_frames)],
        dtype=np.uint8,
    )

    refls = task_self.reflections
    n_total = len(refls)
    if n_total == 0:
        return 0.0, 0.0, 0.0

    x0_flex, x1_flex, y0_flex, y1_flex, z0_flex, z1_flex = refls["bbox"].parts()
    z0_arr = z0_flex.as_numpy_array()
    z1_arr = z1_flex.as_numpy_array()
    dz_arr = z1_arr - z0_arr

    in_bounds = (z0_arr >= frame0) & (z1_arr <= frame1) & (dz_arr > 0)
    is_single_fold_modeller = (
        isinstance(task_self.executor, ProfileModellerExecutorGPU)
        and len(getattr(task_self.executor.profile_fitter, "modellers", [None])) == 1
        and "partiality" in refls
    )
    if is_single_fold_modeller:
        x0_arr = x0_flex.as_numpy_array()
        x1_arr = x1_flex.as_numpy_array()
        y0_arr = y0_flex.as_numpy_array()
        y1_arr = y1_flex.as_numpy_array()
        part_arr = refls["partiality"].as_numpy_array()
        in_bounds = (
            in_bounds
            & (part_arr > 0.99)
            & (x0_arr >= 0)
            & (y0_arr >= 0)
            & (x1_arr <= W)
            & (y1_arr <= H)
        )

    slab_step = 64
    norm_mask = in_bounds & (dz_arr <= slab_step)
    wide_mask = in_bounds & (dz_arr > slab_step)

    has_wide = bool(np.any(wide_mask))
    wide_ind_np = np.nonzero(wide_mask)[0] if has_wide else None
    wide_refl = None
    wide_valid_flags = None
    if has_wide:
        wide_ind = flex.size_t(np.ascontiguousarray(wide_ind_np, dtype=np.uintp))
        wide_refl = refls.select(wide_ind)
        wide_refl["shoebox"] = flex.shoebox(
            wide_refl["panel"],
            wide_refl["bbox"],
            allocate=True,
            flatten=task_self.params.shoebox.flatten,
        )
        wide_valid_flags = np.zeros(len(wide_refl), dtype=np.uint8)

    single_pass_ctx = _DEFERRED_SINGLE_PASS_FITTERS.get(
        id(getattr(task_self.executor, "profile_fitter", None))
    )

    vol_dtype = np.int32
    vol_dtype_code = 4
    vol_invalid_top = 0
    if is_hdf5:
        try:
            h5_layout = _hdf5_frame_layout(path0)
            if (
                h5_layout is not None
                and h5_layout[0] == H
                and h5_layout[1] == W
            ):
                dc = _dtype_to_bshuf_code(h5_layout[2])
                if dc > 0:
                    vol_dtype = h5_layout[2]
                    vol_dtype_code = dc
                    vol_invalid_top = int(h5_layout[3] or 0)
        except Exception:
            pass
    elem_bytes = int(np.dtype(vol_dtype).itemsize)

    try:
        import psutil

        max_cache_bytes = min(
            int(24 * 1024**3), int(psutil.virtual_memory().available * 0.55)
        )
    except Exception:
        max_cache_bytes = int(3.5 * 1024**3)
    can_cache_full_sweep = (
        single_pass_ctx is None
        and slab_chunk_cache is not None
        and (n_frames * H * W * elem_bytes) <= max_cache_bytes
    )
    full_vol = None
    loaded_state = None
    if can_cache_full_sweep:
        cache_key = (path0, frame0, frame1, vol_dtype_code)
        cache_entry = slab_chunk_cache.get(cache_key)
        if cache_entry is not None:
            full_vol, loaded_state = cache_entry
        else:
            full_vol = np.empty((n_frames, H, W), dtype=vol_dtype)
            loaded_state = [0]
            slab_chunk_cache[cache_key] = (full_vol, loaded_state)
        slab_buf = None
        max_buf_frames = n_frames
    else:
        max_norm_dz = int(dz_arr[norm_mask].max()) if np.any(norm_mask) else 1
        overlap = max(0, max_norm_dz - 1)
        max_buf_frames = min(n_frames, slab_step + overlap)
        slab_buf = None  # allocated once the slab layout is known, below

    def _read_chunk_into(f_start, f_end, dst_slice):
        count = f_end - f_start
        if count <= 0:
            return True
        idx0 = f_start - frame0
        idx1 = f_end - frame0
        if is_cbf and cbf_ext is not None:
            return _read_cbf_batch_fast(
                cbf_ext, cbf_paths[idx0:idx1], int(dst_slice.ctypes.data), H * W
            )
        if is_hdf5:
            if _try_read_hdf5_slab_frames_into(
                path0,
                idx0,
                idx1 - idx0,
                dst_slice,
                cache_compressed=(n_frames <= 100),
            ):
                return True
            if dst_slice.dtype != np.int32:
                return False
            for p0 in range(idx0, idx1, 64):
                p1 = min(p0 + 64, idx1)
                vol_t = _try_load_hdf5_raw_volume_gpu(
                    imageset[p0:p1],
                    torch.device("cpu"),
                    pinned_out=torch.from_numpy(dst_slice[p0 - idx0 : p1 - idx0]),
                )
                if vol_t is None or vol_t.dtype != torch.int32:
                    break
            else:
                return True
            # Fast loader declined (e.g. unsupported layout or dtype): use dxtbx.
            idx0 = p0
        if dst_slice.dtype != np.int32:
            return False
        for k in range(idx0, idx1):
            arr = flumpy.to_numpy(imageset.get_raw_data(k)[0])
            if arr.dtype != np.int32:
                return False
            np.copyto(dst_slice[k - (f_start - frame0)], arr)
        return True

    read_time = 0.0
    extract_time = 0.0
    process_time = 0.0

    prev_f1 = frame0

    use_circular_slabs = False
    slab_specs = []
    if (
        single_pass_ctx is not None
        and not has_wide
        and single_pass_ctx.get("is_circular_grid", False)
    ):
        num_z = single_pass_ctx["num_z"]
        scan_f0, scan_f1 = single_pass_ctx["scan_range"]
        step_size_z = float(scan_f1 - scan_f0) / float(num_z)
        xyzpx_np = flumpy.to_numpy(refls["xyzcal.px"]).reshape(-1, 3)
        k_arr = np.floor((xyzpx_np[:, 2] - scan_f0) / step_size_z).astype(np.int32)
        np.clip(k_arr, 0, num_z - 1, out=k_arr)
        k_step = max(1, int(round(slab_step / step_size_z)))
        sim_prev_f0 = frame0
        sim_prev_f1 = frame0
        valid_circular = True
        max_req_buf = 1
        temp_specs = []
        for k0 in range(0, num_z, k_step):
            k1 = min(k0 + k_step, num_z)
            s_sel = norm_mask & (k_arr >= k0) & (k_arr < k1)
            if not np.any(s_sel):
                continue
            s_f0 = int(z0_arr[s_sel].min())
            s_f1 = max(int(z1_arr[s_sel].max()), sim_prev_f1)
            if s_f0 < sim_prev_f0:
                valid_circular = False
                break
            max_req_buf = max(max_req_buf, s_f1 - s_f0)
            temp_specs.append((s_f0, s_f1, s_sel, (k0 * 9, k1 * 9)))
            sim_prev_f0 = s_f0
            sim_prev_f1 = s_f1
        if valid_circular:
            use_circular_slabs = True
            slab_specs = temp_specs
            if full_vol is None and max_req_buf > max_buf_frames:
                max_buf_frames = max_req_buf

    # The slab buffer holds frames [buf_f0, buf_f0 + max_buf_frames). Consecutive slabs
    # overlap by up to ~slab_step frames, so with no spare room every slab would have to
    # move its overlap to the front of the buffer first: gigabytes per slab on a large
    # detector, which dominated the read time. With room for a few more slabs, frames stay
    # where they were decoded and the buffer is compacted only when the next slab no
    # longer fits.
    buf_f0 = frame0
    if full_vol is None:
        frame_bytes = H * W * elem_bytes
        try:
            import psutil

            budget = int(psutil.virtual_memory().available * 0.25)
        except Exception:
            budget = int(2 * 1024**3)
        spare = min(4 * slab_step, max(0, budget // frame_bytes - max_buf_frames))
        max_buf_frames = min(n_frames, max_buf_frames + spare)
        slab_buf = np.empty((max_buf_frames, H, W), dtype=vol_dtype)

    if not use_circular_slabs:
        for z0_start in range(frame0, frame1, slab_step):
            z0_end = min(z0_start + slab_step, frame1)
            slab_sel = norm_mask & (z0_arr >= z0_start) & (z0_arr < z0_end)
            has_norm = bool(np.any(slab_sel))
            if has_norm:
                req_f1 = int(z1_arr[slab_sel].max())
            else:
                req_f1 = z0_end
            if z0_end == frame1:
                req_f1 = frame1
            slab_specs.append((z0_start, req_f1, slab_sel, None))

    if single_pass_ctx is not None and not use_circular_slabs:
        single_pass_ctx["cache_id"] = _shoebox_pack_ext.create_transform_cache(
            single_pass_ctx["fitter"], n_total
        )

    use_slim_sub_refl = (
        type(task_self.executor) is IntegratorExecutorGPU
        and not is_single_fold_modeller
    )
    slim_input_cols = (
        "id",
        "panel",
        "bbox",
        "s1",
        "xyzcal.px",
        "xyzcal.mm",
        "partiality",
        "flags",
    )
    slim_readonly_cols = {
        "id",
        "panel",
        "bbox",
        "s1",
        "xyzcal.px",
        "xyzcal.mm",
        "partiality",
    }

    use_fused_slab_cpp = False
    fused_fitter = None
    fused_cols = None
    fused_base_params = None
    fused_mode = 1
    try:
        if (
            not task_self.params.shoebox.flatten
            and (type(task_self.executor) is IntegratorExecutorGPU or is_single_fold_modeller)
            and len(task_self.experiments) == 1
        ):
            expt = task_self.experiments[0]
            prof = expt.profile
            panel0 = detector[0]
            strat = panel0.get_px_mm_strategy()
            strat_name = strat.name()
            if (
                expt.goniometer is not None
                and expt.scan is not None
                and not expt.scan.is_still()
                and expt.scan.has_property("oscillation")
                and not expt.scan.has_property("time_of_flight")
                and strat_name in ("SimplePxMmStrategy", "ParallaxCorrectedPxMmStrategy")
                and tuple(panel0.get_raw_image_offset()) == (0, 0)
                and hasattr(prof, "_n_sigma")
                and hasattr(prof, "_sigma_b")
                and hasattr(prof, "_sigma_m")
                and isinstance(prof._sigma_b, (int, float))
                and isinstance(prof._sigma_m, (int, float))
            ):
                bg_fn = getattr(flex.reflection_table, "background_algorithm", None)
                bg_inst = bg_fn(task_self.experiments) if bg_fn is not None else None
                if isinstance(bg_inst, AutoBackgroundGPU):
                    bg_inst = bg_inst._impl
                cent_fn = getattr(flex.reflection_table, "centroid_algorithm", None)
                cent_cls = cent_fn.func if isinstance(cent_fn, functools.partial) else cent_fn
                if (
                    isinstance(bg_inst, GLMBackgroundGPU)
                    and bg_inst._model_alg in ("constant3d", "constant2d")
                    and (cent_cls is SimpleCentroidGPU or cent_fn is None)
                ):
                    fitter_ok = False
                    if is_single_fold_modeller:
                        if "profile.index" not in refls:
                            pf = task_self.executor.profile_fitter
                            fused_fitter = pf.modellers[0] if hasattr(pf, "modellers") else pf
                            if len(fused_fitter) == 1:
                                fused_mode = 0
                                fitter_ok = True
                    else:
                        fused_fitter = task_self.executor.profile_fitter
                        if fused_fitter is None or len(fused_fitter) == 1:
                            if single_pass_ctx is not None:
                                fused_mode = 3 if use_circular_slabs else 2
                            else:
                                fused_mode = 1
                            fitter_ok = True
                    if fitter_ok:
                        if "partiality" not in refls:
                            refls["partiality"] = flex.double(n_total, 0.0)
                        for dcol in (
                            "background.mean",
                            "intensity.sum.value",
                            "intensity.sum.variance",
                            "background.sum.value",
                            "background.sum.variance",
                            "intensity.prf.value",
                            "intensity.prf.variance",
                            "profile.correlation",
                        ):
                            if dcol not in refls:
                                refls[dcol] = flex.double(n_total, 0.0)
                        for vcol in (
                            "xyzobs.px.value",
                            "xyzobs.px.variance",
                            "xyzobs.mm.value",
                            "xyzobs.mm.variance",
                        ):
                            if vcol not in refls:
                                refls[vcol] = flex.vec3_double(n_total, (0.0, 0.0, 0.0))
                        for icol in (
                            "num_pixels.valid",
                            "num_pixels.background",
                            "num_pixels.background_used",
                            "num_pixels.foreground",
                        ):
                            if icol not in refls:
                                refls[icol] = flex.int(n_total, 0)
                        fused_cols = (
                            refls["panel"],
                            refls["bbox"],
                            refls["s1"],
                            refls["xyzcal.px"],
                            refls["xyzcal.mm"],
                            refls["partiality"],
                            refls["flags"],
                            refls["background.mean"],
                            refls["intensity.sum.value"],
                            refls["intensity.sum.variance"],
                            refls["background.sum.value"],
                            refls["background.sum.variance"],
                            refls["xyzobs.px.value"],
                            refls["xyzobs.px.variance"],
                            refls["xyzobs.mm.value"],
                            refls["xyzobs.mm.variance"],
                            refls["num_pixels.valid"],
                            refls["num_pixels.background"],
                            refls["num_pixels.background_used"],
                            refls["num_pixels.foreground"],
                            refls["intensity.prf.value"],
                            refls["intensity.prf.variance"],
                            refls["profile.correlation"],
                        )
                        sat = float(panel0.get_trusted_range()[1])
                        delta_b = float(prof._n_sigma * prof._sigma_b)
                        valid_fg_thr = float(
                            getattr(task_self.executor, "valid_foreground_threshold", 0.75)
                        )
                        bg_alg_code = 0 if bg_inst._model_alg == "constant3d" else 1
                        px2mm_mode = 1 if strat_name == "ParallaxCorrectedPxMmStrategy" else 0
                        mu = float(strat.mu()) if px2mm_mode == 1 else 0.0
                        t0 = float(strat.t0()) if px2mm_mode == 1 else 0.0
                        fused_base_params = (
                            expt.beam,
                            expt.detector,
                            expt.goniometer,
                            expt.scan,
                            int(static_mask_np.ctypes.data),
                            tr_min,
                            tr_max,
                            H,
                            W,
                            vol_dtype_code,
                            vol_invalid_top,
                            sat,
                            delta_b,
                            valid_fg_thr,
                            bg_alg_code,
                            int(bg_inst._min_pixels),
                            float(bg_inst._tuning_constant),
                            int(bg_inst._max_iter),
                            px2mm_mode,
                            mu,
                            t0,
                            fused_mode,
                            int(single_pass_ctx["cache_id"] or 0)
                            if single_pass_ctx is not None
                            else 0,
                        )
                        use_fused_slab_cpp = True
    except Exception:
        use_fused_slab_cpp = False

    try:
        for z0_start, req_f1, slab_sel, circ_range in slab_specs:
            has_norm = bool(np.any(slab_sel))
            slab_f1 = max(req_f1, prev_f1)

            if not has_norm and slab_f1 == prev_f1:
                continue

            st_r = time_fn()
            if full_vol is not None:
                cur_loaded_f = frame0 + loaded_state[0]
                if slab_f1 > cur_loaded_f:
                    ok = _read_chunk_into(
                        cur_loaded_f,
                        slab_f1,
                        full_vol[cur_loaded_f - frame0 : slab_f1 - frame0],
                    )
                    if not ok:
                        slab_chunk_cache.pop((path0, frame0, frame1, vol_dtype_code), None)
                        return None
                    loaded_state[0] = slab_f1 - frame0
                new_f0 = max(z0_start, prev_f1)
                n_new = slab_f1 - new_f0
            else:
                if slab_f1 - buf_f0 > max_buf_frames:
                    # Compact: move the frames this slab shares with the last one
                    # ([z0_start, prev_f1)) to the front of the buffer.
                    _shift_frames_down(
                        slab_buf, z0_start - buf_f0, max(0, prev_f1 - z0_start)
                    )
                    buf_f0 = z0_start
                new_f0 = max(z0_start, prev_f1)
                n_new = slab_f1 - new_f0
                if n_new > 0:
                    ok = _read_chunk_into(
                        new_f0, slab_f1, slab_buf[new_f0 - buf_f0 : slab_f1 - buf_f0]
                    )
                    if not ok:
                        if single_pass_ctx is not None:
                            # fit_profiles() deferred modelling to this pass, so the
                            # non-slab fallback would fit with an empty profile model.
                            raise RuntimeError(
                                f"dials_gpu: could not read frames {new_f0}-{slab_f1} "
                                f"of {path0} for single-pass profile modelling"
                            )
                        return None
            read_time += time_fn() - st_r

            if has_wide and n_new > 0:
                st_e = time_fn()
                if full_vol is not None:
                    new_view = full_vol[new_f0 - frame0 : slab_f1 - frame0]
                else:
                    new_view = slab_buf[new_f0 - buf_f0 : slab_f1 - buf_f0]
                rej_new = np.ascontiguousarray(
                    rejected_arr[new_f0 - frame0 : slab_f1 - frame0]
                )
                _shoebox_pack_ext.extract_wide_shoeboxes_slice_from_volume_typed(
                    wide_refl["shoebox"],
                    int(new_view.ctypes.data),
                    int(static_mask_np.ctypes.data),
                    int(rej_new.ctypes.data),
                    vol_dtype_code,
                    vol_invalid_top,
                    tr_min,
                    tr_max,
                    new_f0,
                    slab_f1,
                    H,
                    W,
                    int(wide_valid_flags.ctypes.data),
                    (poly_offs_ptr, poly_bboxes_ptr, poly_verts_ptr)
                    if poly_offs_ptr
                    else None,
                )
                extract_time += time_fn() - st_e

            prev_f1 = slab_f1

            if has_norm:
                slab_ind_np = np.nonzero(slab_sel)[0]
                slab_ind = flex.size_t(np.ascontiguousarray(slab_ind_np, dtype=np.uintp))
                if full_vol is not None:
                    slab_view = full_vol[z0_start - frame0 : slab_f1 - frame0]
                else:
                    slab_view = slab_buf[z0_start - buf_f0 : slab_f1 - buf_f0]
                rej_view = np.ascontiguousarray(
                    rejected_arr[z0_start - frame0 : slab_f1 - frame0]
                )

                if use_fused_slab_cpp:
                    st_p = time_fn()
                    prof_b = int(circ_range[0]) if circ_range is not None else 0
                    prof_e = int(circ_range[1]) if circ_range is not None else 0
                    bp = fused_base_params
                    call_params = (
                        bp[0],
                        bp[1],
                        bp[2],
                        bp[3],
                        int(slab_view.ctypes.data),
                        bp[4],
                        int(rej_view.ctypes.data),
                        bp[5],
                        bp[6],
                        z0_start,
                        slab_f1,
                        bp[7],
                        bp[8],
                        bp[9],
                        bp[10],
                        bp[11],
                        bp[12],
                        bp[13],
                        bp[14],
                        bp[15],
                        bp[16],
                        bp[17],
                        bp[18],
                        bp[19],
                        bp[20],
                        bp[21],
                        bp[22],
                        prof_b,
                        prof_e,
                        poly_offs_ptr,
                        poly_bboxes_ptr,
                        poly_verts_ptr,
                    )
                    _shoebox_pack_ext.integrate_slab_from_volume_fast(
                        fused_fitter, slab_ind, fused_cols, call_params
                    )
                    process_time += time_fn() - st_p
                    continue

                if use_slim_sub_refl:
                    sub_refl = flex.reflection_table()
                    for col in slim_input_cols:
                        if col in refls:
                            sub_refl[col] = refls[col].select(slab_ind)
                else:
                    sub_refl = refls.select(slab_ind)
                sub_refl["shoebox"] = flex.shoebox(
                    sub_refl["panel"],
                    sub_refl["bbox"],
                    allocate=False,
                    flatten=task_self.params.shoebox.flatten,
                )

                st_e = time_fn()
                n_sub = len(sub_refl)
                valid_flags = np.empty(n_sub, dtype=np.uint8)
                n_valid = _shoebox_pack_ext.extract_shoeboxes_from_volume_typed(
                    sub_refl["shoebox"],
                    int(slab_view.ctypes.data),
                    int(static_mask_np.ctypes.data),
                    int(rej_view.ctypes.data),
                    vol_dtype_code,
                    vol_invalid_top,
                    tr_min,
                    tr_max,
                    z0_start,
                    slab_f1,
                    H,
                    W,
                    int(valid_flags.ctypes.data),
                    (poly_offs_ptr, poly_bboxes_ptr, poly_verts_ptr)
                    if poly_offs_ptr
                    else None,
                )
                if (
                    abs(float(detector[0].get_pedestal())) > 1e-7
                    or abs(float(detector[0].get_gain()) - 1.0) > 1e-7
                ):
                    _shoebox_pack_ext.apply_pedestal_gain_shoeboxes(
                        sub_refl["shoebox"],
                        float(detector[0].get_pedestal()),
                        float(detector[0].get_gain()),
                    )
                extract_time += time_fn() - st_e

                st_p = time_fn()
                if single_pass_ctx is not None:
                    single_pass_ctx["circular_prof_range"] = circ_range
                if n_valid == n_sub and n_sub > 0:
                    if single_pass_ctx is not None:
                        single_pass_ctx["active_slab_ind"] = slab_ind
                    task_self.executor.process(slab_f1 - 1, sub_refl)
                elif n_valid > 0:
                    v_ind = flex.size_t(
                        np.ascontiguousarray(np.nonzero(valid_flags)[0], dtype=np.uintp)
                    )
                    if single_pass_ctx is not None:
                        single_pass_ctx["active_slab_ind"] = slab_ind.select(v_ind)
                    v_refl = sub_refl.select(v_ind)
                    task_self.executor.process(slab_f1 - 1, v_refl)
                    if not is_single_fold_modeller:
                        sub_refl.set_selected(v_ind, v_refl)
                _shoebox_pack_ext.parallel_deallocate_shoeboxes(sub_refl["shoebox"])
                del sub_refl["shoebox"]
                if not is_single_fold_modeller:
                    if use_slim_sub_refl:
                        for col in sub_refl.keys():
                            if col not in slim_readonly_cols:
                                if col not in refls:
                                    refls[col] = type(sub_refl[col])(n_total)
                                refls[col].set_selected(slab_ind, sub_refl[col])
                    else:
                        refls.set_selected(slab_ind, sub_refl)
                process_time += time_fn() - st_p

        if has_wide:
            if prev_f1 < frame1:
                st_r = time_fn()
                n_rem = frame1 - prev_f1
                if full_vol is not None:
                    cur_loaded_f = frame0 + loaded_state[0]
                    if frame1 > cur_loaded_f:
                        ok = _read_chunk_into(
                            cur_loaded_f,
                            frame1,
                            full_vol[cur_loaded_f - frame0 : frame1 - frame0],
                        )
                        if not ok:
                            slab_chunk_cache.pop((path0, frame0, frame1, vol_dtype_code), None)
                            return None
                        loaded_state[0] = frame1 - frame0
                    rem_buf = full_vol[prev_f1 - frame0 : frame1 - frame0]
                else:
                    rem_buf = slab_buf[:n_rem] if n_rem <= max_buf_frames else np.empty((n_rem, H, W), dtype=vol_dtype)
                    ok = _read_chunk_into(prev_f1, frame1, rem_buf)
                    if not ok:
                        return None
                read_time += time_fn() - st_r

                st_e = time_fn()
                rej_rem = np.ascontiguousarray(
                    rejected_arr[prev_f1 - frame0 : frame1 - frame0]
                )
                _shoebox_pack_ext.extract_wide_shoeboxes_slice_from_volume_typed(
                    wide_refl["shoebox"],
                    int(rem_buf.ctypes.data),
                    int(static_mask_np.ctypes.data),
                    int(rej_rem.ctypes.data),
                    vol_dtype_code,
                    vol_invalid_top,
                    tr_min,
                    tr_max,
                    prev_f1,
                    frame1,
                    H,
                    W,
                    int(wide_valid_flags.ctypes.data),
                    (poly_offs_ptr, poly_bboxes_ptr, poly_verts_ptr)
                    if poly_offs_ptr
                    else None,
                )
                extract_time += time_fn() - st_e

            st_p = time_fn()
            if (
                abs(float(detector[0].get_pedestal())) > 1e-7
                or abs(float(detector[0].get_gain()) - 1.0) > 1e-7
            ):
                _shoebox_pack_ext.apply_pedestal_gain_shoeboxes(
                    wide_refl["shoebox"],
                    float(detector[0].get_pedestal()),
                    float(detector[0].get_gain()),
                )
            n_wide = len(wide_refl)
            n_w_valid = int(np.count_nonzero(wide_valid_flags))
            if n_w_valid == n_wide and n_wide > 0:
                if single_pass_ctx is not None:
                    single_pass_ctx["active_slab_ind"] = wide_ind
                task_self.executor.process(frame1 - 1, wide_refl)
            elif n_w_valid > 0:
                wv_ind = flex.size_t(
                    np.ascontiguousarray(np.nonzero(wide_valid_flags)[0], dtype=np.uintp)
                )
                if single_pass_ctx is not None:
                    single_pass_ctx["active_slab_ind"] = wide_ind.select(wv_ind)
                wv_refl = wide_refl.select(wv_ind)
                task_self.executor.process(frame1 - 1, wv_refl)
                if not is_single_fold_modeller:
                    wide_refl.set_selected(wv_ind, wv_refl)
            _shoebox_pack_ext.parallel_deallocate_shoeboxes(wide_refl["shoebox"])
            del wide_refl["shoebox"]
            if not is_single_fold_modeller:
                if use_slim_sub_refl:
                    for col in wide_refl.keys():
                        if col not in slim_readonly_cols:
                            if col not in refls:
                                refls[col] = type(wide_refl[col])(n_total)
                            refls[col].set_selected(wide_ind, wide_refl[col])
                else:
                    refls.set_selected(wide_ind, wide_refl)
            process_time += time_fn() - st_p

        if single_pass_ctx is not None:
            st_p = time_fn()
            fitter_single = single_pass_ctx["fitter"]
            if use_circular_slabs:
                _shoebox_pack_ext.mark_modeller_finalized(fitter_single)
                finalized_fitter = fitter_single
            else:
                fitter_single.finalize()
                finalized_fitter = fitter_single
                val = flex.double(n_total, 0.0)
                var = flex.double(n_total, 0.0)
                cor = flex.double(n_total, 0.0)
                flags = refls["flags"]
                _shoebox_pack_ext.parallel_fit_from_cache(
                    finalized_fitter,
                    single_pass_ctx["cache_id"],
                    refls["panel"],
                    refls["xyzcal.px"],
                    flags,
                    val,
                    var,
                    cor,
                )
                refls["intensity.prf.value"] = val
                refls["intensity.prf.variance"] = var
                refls["profile.correlation"] = cor
                refls["flags"] = flags
            integrator_obj = single_pass_ctx["integrator"]
            integrator_obj.profile_model_report = _dials_integrator.ProfileModelReport(
                integrator_obj.experiments,
                finalized_fitter,
                refls,
            )
            task_self.executor.profile_fitter = finalized_fitter
            process_time += time_fn() - st_p
    finally:
        if single_pass_ctx is not None:
            _DEFERRED_SINGLE_PASS_FITTERS.pop(id(single_pass_ctx["fitter"]), None)
            if single_pass_ctx.get("cache_id") is not None:
                _shoebox_pack_ext.free_transform_cache(single_pass_ctx["cache_id"])
                single_pass_ctx["cache_id"] = None

    return read_time, extract_time, process_time


class IntegratorGPU(Integrator):
    """
    Base GPU Integrator class using `IntegratorExecutorGPU` and `FrameSlicedIntegratorExecutorGPU`.
    Caches `make_image(image, mask)` across the profile-modelling, validation, and integration
    passes when running single-process on short sweeps (<= 100 frames) so HDF5/CBF frames are
    only decompressed from disk once, and uses OpenMP C++ direct volume extraction + single-batch
    GPU execution for single-panel HDF5/NeXus and CBF sweeps.
    """

    ExecutorClass = IntegratorExecutorGPU

    def fit_profiles(self):
        try:
            if (
                self.ProcessorClass is Processor3D
                and not self.params.frame_slice_shoeboxes
                and len(self.experiments) == 1
                and self.params.integration.mp.nproc == 1
                and self.params.integration.mp.njobs == 1
                and not self.params.modelling.debug.output
                and not self.params.integration.debug.output
                and not self.params.debug_reference_output
                and self.params.integration.block.size
                in (libtbx.Auto, "auto", "Auto", None)
                and not self.params.integration.block.force
                and self.params.profile.fitting
                and self.experiments[0].profile is not None
                and self.experiments[0].profile.fitting_class() is not None
            ):
                exp = self.experiments[0]
                imageset = exp.imageset
                detector = imageset.get_detector()
                dyn_ok = not imageset.has_dynamic_mask()
                if not dyn_ok:
                    masker = imageset.masker() if hasattr(imageset, "masker") else None
                    dyn_ok = (
                        masker is not None
                        and hasattr(masker, "project_extrema")
                        and exp.scan is not None
                    )
                if (
                    imageset is not None
                    and len(detector) == 1
                    and dyn_ok
                    and imageset.external_lookup.pedestal.data.empty()
                    and imageset.external_lookup.gain.data.empty()
                ):
                    path0 = imageset.get_path(0)
                    n_frames = len(imageset)
                    panel0_sz = detector[0].get_image_size()
                    if (
                        path0
                        and n_frames > 64
                        and (
                            path0.endswith((".nxs", ".h5", ".hdf5"))
                            or _is_supported_batch_file(
                                path0, int(panel0_sz[1]), int(panel0_sz[0])
                            )
                        )
                    ):
                        selection = self.reflections.get_flags(
                            self.reflections.flags.reference_spot
                        )
                        n_ref = selection.count(True)
                        if n_ref > 0:
                            num_folds = 1
                            if self.params.profile.validation.number_of_partitions > 1:
                                k_max = int(
                                    math.floor(
                                        n_ref
                                        / self.params.profile.validation.min_partition_size
                                    )
                                )
                                num_folds = max(
                                    1,
                                    min(
                                        k_max,
                                        self.params.profile.validation.number_of_partitions,
                                    ),
                                )
                            if num_folds == 1:
                                fitter_single = (
                                    _dials_integrator.MultiExpProfileModeller()
                                )
                                mod0 = exp.profile.fitting_class()(exp)
                                fitter_single.add(mod0)
                                init_args = (
                                    mod0.__getinitargs__()
                                    if hasattr(mod0, "__getinitargs__")
                                    else ()
                                )
                                is_circ = (
                                    len(init_args) == 12
                                    and int(init_args[10]) == 3
                                    and int(init_args[11]) == 1
                                    and len(exp.detector) == 1
                                    and exp.scan is not None
                                    and not exp.scan.is_still()
                                )
                                _DEFERRED_SINGLE_PASS_FITTERS[id(fitter_single)] = {
                                    "integrator": self,
                                    "fitter": fitter_single,
                                    "selection": selection,
                                    "cache_id": None,
                                    "active_slab_ind": None,
                                    "circular_prof_range": None,
                                    "is_circular_grid": is_circ,
                                    "num_z": int(init_args[8]) if is_circ else 0,
                                    "scan_range": exp.scan.get_array_range() if is_circ else (0, 0),
                                }
                                return fitter_single
        except Exception:
            pass
        return super().fit_profiles()

    def integrate(self):
        if torch.cuda.is_available() and torch.get_num_threads() > 1:
            torch.set_num_threads(1)
        orig_modeller_exec = _dials_integrator.ProfileModellerExecutor
        orig_validator_exec = _dials_integrator.ProfileValidatorExecutor
        orig_pprint_p3d = _dials_integrator.pprint.profile3d
        _dials_integrator.ProfileModellerExecutor = ProfileModellerExecutorGPU
        _dials_integrator.ProfileValidatorExecutor = ProfileValidatorExecutorGPU
        if not _dials_integrator.logger.isEnabledFor(logging.DEBUG):
            _dials_integrator.pprint.profile3d = lambda *a, **k: ""

        # Enable fast task execution when nproc == 1; only cache full decoded frames in RAM
        # for short sweeps (<= 100 frames). For longer HDF5 sweeps, _HDF5_COMPRESSED_CACHE
        # caches compressed bitshuffle-LZ4 chunks across passes and extracts shoeboxes in C++ OpenMP.
        use_frame_cache = (
            self.params.integration.mp.nproc == 1
            and self.params.integration.mp.njobs == 1
        )
        can_cache_frames = (
            sum(len(e.imageset) for e in self.experiments if e.imageset is not None) <= 100
        )
        frame_cache = {}
        slab_chunk_cache = {}
        orig_task_call = _dials_processor.Task.__call__

        if use_frame_cache:
            make_image = _dials_processor.make_image
            ShoeboxProcessor = _dials_processor.ShoeboxProcessor
            job_global = _dials_processor.job
            time_fn = _dials_processor.time

            def _cached_task_call(task_self):
                start_time = time_fn()
                job_global.index = task_self.index

                exp_id = list(set(task_self.reflections["id"]))
                root_imageset = task_self.experiments[exp_id[0]].imageset
                for i in exp_id[1:]:
                    assert task_self.experiments[i].imageset == root_imageset, (
                        "Task can only handle 1 imageset"
                    )

                frame0, frame1 = task_self.job
                try:
                    allowed_range = root_imageset.get_array_range()
                except Exception:
                    allowed_range = 0, len(root_imageset)

                try:
                    assert frame0 < frame1
                    assert allowed_range[1] > allowed_range[0]
                    assert frame0 >= allowed_range[0]
                    assert frame1 <= allowed_range[1]
                    assert (frame1 - frame0) <= len(root_imageset)
                    imageset = root_imageset
                    if len(imageset) > 1:
                        index0 = frame0 - allowed_range[0]
                        index1 = frame1 - allowed_range[0]
                        imageset = imageset[index0:index1]
                except Exception as e:
                    raise RuntimeError(f"Programmer Error: bad array range: {e}")

                try:
                    frame0, frame1 = imageset.get_array_range()
                except Exception:
                    frame0, frame1 = (0, len(imageset))

                task_self.executor.initialize(frame0, frame1, task_self.reflections)

                slab_res = _try_run_slabbed_volume_integration(
                    task_self,
                    imageset,
                    frame0,
                    frame1,
                    time_fn,
                    slab_chunk_cache=slab_chunk_cache,
                )
                if slab_res is not None:
                    read_time, extract_time, process_time = slab_res
                    task_self.executor.finalize()
                    return _dials_processor.dials.algorithms.integration.Result(
                        index=task_self.index,
                        reflections=task_self.reflections,
                        data=task_self.executor.data(),
                        read_time=read_time,
                        extract_time=extract_time,
                        process_time=process_time,
                        total_time=time_fn() - start_time,
                    )

                task_self.reflections["shoebox"] = flex.shoebox(
                    task_self.reflections["panel"],
                    task_self.reflections["bbox"],
                    allocate=False,
                    flatten=task_self.params.shoebox.flatten,
                )

                st_read = time_fn()
                fast_vol = _try_get_hdf5_volume_and_mask_cpu(
                    imageset, task_self.params.lookup.mask, cache_host_vol=can_cache_frames
                )
                if fast_vol is not None:
                    vol_np, static_mask_np, tr_min, tr_max, H, W = fast_vol
                    rejected_arr = np.array(
                        [
                            1 if imageset.is_marked_for_rejection(i) else 0
                            for i in range(len(imageset))
                        ],
                        dtype=np.uint8,
                    )
                    read_time = time_fn() - st_read

                    st_ext = time_fn()
                    is_single_fold_modeller = (
                        isinstance(task_self.executor, ProfileModellerExecutorGPU)
                        and len(
                            getattr(
                                task_self.executor.profile_fitter, "modellers", [None]
                            )
                        )
                        == 1
                        and "partiality" in task_self.reflections
                        and not task_self.params.debug.output
                    )
                    if is_single_fold_modeller:
                        x0_f, x1_f, y0_f, y1_f, z0_f, z1_f = (
                            task_self.reflections["bbox"].parts()
                        )
                        part_np = task_self.reflections["partiality"].as_numpy_array()
                        mod_ok = (
                            (part_np > 0.99)
                            & (x0_f.as_numpy_array() >= 0)
                            & (y0_f.as_numpy_array() >= 0)
                            & (x1_f.as_numpy_array() <= W)
                            & (y1_f.as_numpy_array() <= H)
                            & (z0_f.as_numpy_array() >= frame0)
                            & (z1_f.as_numpy_array() <= frame1)
                        )
                        ok_ind = flex.size_t(
                            np.ascontiguousarray(np.nonzero(mod_ok)[0], dtype=np.uintp)
                        )
                        if len(ok_ind) > 0:
                            sub_refl = task_self.reflections.select(ok_ind)
                            valid_flags = np.empty(len(sub_refl), dtype=np.uint8)
                            n_valid = _shoebox_pack_ext.extract_shoeboxes_from_volume(
                                sub_refl["shoebox"],
                                int(vol_np.ctypes.data),
                                int(static_mask_np.ctypes.data),
                                int(rejected_arr.ctypes.data),
                                tr_min,
                                tr_max,
                                frame0,
                                frame1,
                                H,
                                W,
                                int(valid_flags.ctypes.data),
                            )
                            extract_time = time_fn() - st_ext
                            st_proc = time_fn()
                            if n_valid > 0:
                                task_self.executor.process(frame1 - 1, sub_refl)
                            _shoebox_pack_ext.parallel_deallocate_shoeboxes(sub_refl["shoebox"])
                            del sub_refl["shoebox"]
                            process_time = time_fn() - st_proc
                        else:
                            extract_time = time_fn() - st_ext
                            process_time = 0.0
                    else:
                        n_refl = len(task_self.reflections)
                        valid_flags = np.empty(n_refl, dtype=np.uint8)
                        n_valid = _shoebox_pack_ext.extract_shoeboxes_from_volume(
                            task_self.reflections["shoebox"],
                            int(vol_np.ctypes.data),
                            int(static_mask_np.ctypes.data),
                            int(rejected_arr.ctypes.data),
                            tr_min,
                            tr_max,
                            frame0,
                            frame1,
                            H,
                            W,
                            int(valid_flags.ctypes.data),
                        )
                        extract_time = time_fn() - st_ext

                        st_proc = time_fn()
                        if n_valid == n_refl and n_refl > 0:
                            task_self.executor.process(frame1 - 1, task_self.reflections)
                        elif n_valid > 0:
                            ind = flex.size_t(
                                np.ascontiguousarray(
                                    np.nonzero(valid_flags)[0], dtype=np.uintp
                                )
                            )
                            sub_refl = task_self.reflections.select(ind)
                            task_self.executor.process(frame1 - 1, sub_refl)
                            task_self.reflections.set_selected(ind, sub_refl)
                        process_time = time_fn() - st_proc
                else:
                    processor = ShoeboxProcessor(
                        task_self.reflections,
                        len(imageset.get_detector()),
                        frame0,
                        frame1,
                        task_self.params.debug.output,
                    )

                    read_time = 0.0
                    root_key = id(root_imageset)
                    lookup_key = id(task_self.params.lookup.mask)
                    for i in range(len(imageset)):
                        st = time_fn()
                        rejected = imageset.is_marked_for_rejection(i)
                        cache_key = (root_key, frame0 + i, lookup_key, rejected)
                        c_img = frame_cache.get(cache_key)
                        if c_img is None:
                            image = imageset.get_corrected_data(i)
                            if rejected:
                                mask = tuple(
                                    flex.bool(im.accessor(), False) for im in image
                                )
                            else:
                                mask = imageset.get_mask(i)
                                if task_self.params.lookup.mask is not None:
                                    assert len(mask) == len(
                                        task_self.params.lookup.mask
                                    ), (
                                        "Mask/Image are incorrect size %d %d"
                                        % (
                                            len(mask),
                                            len(task_self.params.lookup.mask),
                                        )
                                    )
                                    mask = tuple(
                                        m1 & m2
                                        for m1, m2 in zip(
                                            task_self.params.lookup.mask, mask
                                        )
                                    )
                            c_img = make_image(image, mask)
                            if can_cache_frames:
                                frame_cache[cache_key] = c_img
                            del image
                            del mask
                        read_time += time_fn() - st
                        processor.next(c_img, task_self.executor)
                    assert processor.finished(), "Data processor is not finished"
                    extract_time = processor.extract_time()
                    process_time = processor.process_time()

                if task_self.params.debug.output and task_self.params.debug.separate_files:
                    output = task_self.reflections
                    if task_self.params.debug.select is not None:
                        output = output.select(task_self.params.debug.select(output))
                    if task_self.params.debug.split_experiments:
                        output = output.split_by_experiment_id()
                        for table in output:
                            i = table["id"][0]
                            table.as_file("shoeboxes_%d_%d.refl" % (task_self.index, i))
                    else:
                        output.as_file("shoeboxes_%d.refl" % task_self.index)

                if task_self.params.debug.separate_files or not task_self.params.debug.output:
                    del task_self.reflections["shoebox"]

                task_self.executor.finalize()

                return _dials_processor.dials.algorithms.integration.Result(
                    index=task_self.index,
                    reflections=task_self.reflections,
                    data=task_self.executor.data(),
                    read_time=read_time,
                    extract_time=extract_time,
                    process_time=process_time,
                    total_time=time_fn() - start_time,
                )

            _dials_processor.Task.__call__ = _cached_task_call

        try:
            if self.params.frame_slice_shoeboxes:
                self.ExecutorClass = FrameSlicedIntegratorExecutorGPU
                self.params.frame_slice_shoeboxes = False
                try:
                    return super().integrate()
                finally:
                    self.params.frame_slice_shoeboxes = True
                    self.ExecutorClass = IntegratorExecutorGPU
            return super().integrate()
        finally:
            if use_frame_cache:
                _dials_processor.Task.__call__ = orig_task_call
                frame_cache.clear()
                slab_chunk_cache.clear()
            _dials_integrator.ProfileModellerExecutor = orig_modeller_exec
            _dials_integrator.ProfileValidatorExecutor = orig_validator_exec
            _dials_integrator.pprint.profile3d = orig_pprint_p3d


class Integrator3DGPU(IntegratorGPU):
    """GPU-accelerated 3D integrator."""

    initialize_reflections = staticmethod(_initialize_rotation_gpu)
    ProcessorClass = Processor3D
    finalize_reflections = staticmethod(_finalize_rotation_gpu)


class IntegratorFlat3DGPU(IntegratorGPU):
    """GPU-accelerated Flat3D integrator."""

    initialize_reflections = staticmethod(_initialize_rotation_gpu)
    ProcessorClass = ProcessorFlat3D
    finalize_reflections = staticmethod(_finalize_rotation_gpu)


class Integrator2DGPU(IntegratorGPU):
    """GPU-accelerated 2D integrator."""

    initialize_reflections = staticmethod(_initialize_rotation_gpu)
    ProcessorClass = Processor2D
    finalize_reflections = staticmethod(_finalize_rotation_gpu)


class IntegratorSingle2DGPU(IntegratorGPU):
    """GPU-accelerated Single2D integrator."""

    initialize_reflections = staticmethod(_initialize_rotation_gpu)
    ProcessorClass = ProcessorSingle2D
    finalize_reflections = staticmethod(_finalize_rotation_gpu)


class IntegratorStillsGPU(IntegratorGPU):
    """GPU-accelerated Stills integrator."""

    initialize_reflections = staticmethod(_initialize_stills_gpu)
    ProcessorClass = ProcessorStills
    finalize_reflections = staticmethod(_finalize_stills)


class Integrator3DThreadedGPU(Integrator3DThreaded):
    """GPU-compatible 3D Threaded integrator."""

    def initialise(self):
        _initialize_rotation_gpu(self.experiments, self.params.integration, self.reflections)

    def finalise(self):
        self.reflections, self.experiments = _finalize_rotation_gpu(
            self.reflections, self.experiments, self.params
        )


def create_integrator_gpu(params, experiments, reflections):
    """
    Create a GPU integrator object with a given configuration.
    Matches `dials.algorithms.integration.integrator.create_integrator`.
    """
    for exp in experiments:
        if exp.imageset is None:
            raise Sorry(
                """
      One or more experiment does not contain an imageset. Access to the
      image data is crucial for integration.
    """
            )

    if params.integration.lookup.mask and isinstance(
        params.integration.lookup.mask, str
    ):
        with open(params.integration.lookup.mask, "rb") as infile:
            params.integration.lookup.mask = pickle.load(infile, encoding="bytes")

    if params.integration.mp.nproc is libtbx.Auto:
        params.integration.mp.nproc = 1

    BackgroundAlgorithm = _get_background_cls_gpu(
        params.integration.background.algorithm
    )
    flex.reflection_table.background_algorithm = staticmethod(
        functools.partial(BackgroundAlgorithm, params)
    )
    CentroidAlgorithm = _get_centroid_cls_gpu(
        params.integration.centroid.algorithm
    )
    flex.reflection_table.centroid_algorithm = staticmethod(
        functools.partial(CentroidAlgorithm, params)
    )

    if params.integration.integrator in ("auto", "Auto", libtbx.Auto):
        if experiments.all_stills():
            params.integration.integrator = "stills"
        else:
            params.integration.integrator = "3d"

    IntegratorClass = {
        "3d": Integrator3DGPU,
        "flat3d": IntegratorFlat3DGPU,
        "2d": Integrator2DGPU,
        "single2d": IntegratorSingle2DGPU,
        "stills": IntegratorStillsGPU,
        "3d_threaded": Integrator3DThreadedGPU,
    }.get(params.integration.integrator)
    if not IntegratorClass:
        raise ValueError(f"Unknown integration type {params.integration.integrator}")

    if params.integration.frame_slice_shoeboxes and any(
        experiment.is_still() for experiment in experiments
    ):
        raise Sorry(
            """
      frame_slice_shoeboxes=True cannot be used with still experiments, as
      there is no rotation scan from which to calculate per-frame data.
    """
        )

    if (
        params.integration.frame_slice_shoeboxes
        and IntegratorClass is IntegratorFlat3DGPU
    ):
        raise Sorry(
            """
      frame_slice_shoeboxes=True cannot be used with integrator=flat3d, as
      flattened shoeboxes have had their frames summed together.
    """
        )

    if experiments.all_stills():
        for experiment in experiments:
            experiment.scan = None

    return IntegratorClass(experiments, reflections, params)
