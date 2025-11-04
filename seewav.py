#!/usr/bin/env python3
# This is free and unencumbered software released into the public domain. For more detail,
# see the LICENCE file at https://github.com/adefossez/seewav
# Original author: adefossez
"""
Generates a nice waveform visualization from an audio file, save it as a mp4 file.
"""

import argparse
import json
import math
import subprocess as sp
import sys
import tempfile
from pathlib import Path
from io import BytesIO
import re
import bisect
import colorsys

import cairo
import numpy as np
import tqdm
from PIL import Image, ImageOps
import os
from concurrent.futures import ProcessPoolExecutor

# Try to import CuPy for GPU acceleration, fallback to NumPy if not available
try:
    import cupy as cp
    from cupyx.scipy import signal as cusignal

    _has_gpu = True
    _xp = cp  # Use CuPy as the array module
except ImportError:
    _has_gpu = False
    _xp = np  # Fallback to NumPy
    cp = None
    cusignal = None

_is_main = False


def colorize(text, color):
    """
    Wrap `text` with ANSI `color` code. See
    https://stackoverflow.com/questions/4842424/list-of-ansi-color-escape-sequences
    """
    code = f"\033[{color}m"
    restore = "\033[0m"
    return "".join([code, text, restore])


def fatal(msg):
    """
    Something bad happened. Does nothing if this module is not __main__.
    Display an error message and abort.
    """
    if _is_main:
        head = "error: "
        if sys.stderr.isatty():
            head = colorize("error: ", 1)
        print(head + str(msg), file=sys.stderr)
        sys.exit(1)


def read_info(media):
    """
    Return some info on the media file.
    """
    proc = sp.run(
        [
            "ffprobe",
            "-loglevel",
            "panic",
            str(media),
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ],
        capture_output=True,
    )
    if proc.returncode:
        raise IOError(f"{media} does not exist or is of a wrong type.")
    return json.loads(proc.stdout.decode("utf-8"))


def read_audio(audio, seek=None, duration=None):
    """
    Read the `audio` file, starting at `seek` (or 0) seconds for `duration` (or all)  seconds.
    Returns `float[channels, samples]`.
    """

    info = read_info(audio)
    channels = None
    stream = info["streams"][0]
    if stream["codec_type"] != "audio":
        raise ValueError(f"{audio} should contain only audio.")
    channels = stream["channels"]
    samplerate = float(stream["sample_rate"])

    # Good old ffmpeg
    command = ["ffmpeg", "-y"]
    command += ["-loglevel", "panic"]
    if seek is not None:
        command += ["-ss", str(seek)]
    command += ["-i", audio]
    if duration is not None:
        command += ["-t", str(duration)]
    command += ["-f", "f32le"]
    command += ["-"]

    proc = sp.run(command, check=True, capture_output=True)
    wav = np.frombuffer(proc.stdout, dtype=np.float32)
    # Move to GPU if available
    if _has_gpu:
        wav = cp.asarray(wav)
    wav = wav.reshape(-1, channels).T
    return wav, samplerate


def sigmoid(x):
    """Sigmoid function, works with both NumPy and CuPy arrays."""
    return 1 / (1 + _xp.exp(-x))


def envelope(wav, window, stride):
    """
    Extract the envelope of the waveform `wav` (float[samples]), using average pooling
    with `window` samples and the given `stride`. GPU-accelerated if available.
    """
    # Move to GPU if available
    if _has_gpu and not isinstance(wav, cp.ndarray):
        wav_gpu = cp.asarray(wav)
    elif _has_gpu:
        wav_gpu = wav
    else:
        wav_gpu = wav

    # Vectorized average pooling using convolution and striding
    padded = _xp.pad(wav_gpu, window // 2)
    positive = _xp.maximum(padded, 0.0)
    kernel = _xp.ones(window, dtype=positive.dtype) / float(window)

    # Use GPU-accelerated convolution if available, otherwise fallback to NumPy
    if _has_gpu:
        # Use CuPy's scipy.signal.convolve for GPU-accelerated convolution
        averaged = cusignal.convolve(positive, kernel, mode="valid")
    else:
        averaged = np.convolve(positive, kernel, mode="valid")

    # Match the original number of steps produced by the Python loop
    total_steps = (len(padded) - window) // stride
    averaged = averaged[: total_steps * stride : stride]
    # Apply compressor
    out = 1.9 * (sigmoid(2.5 * averaged) - 0.5)
    # Convert back to NumPy if needed (for compatibility with Cairo)
    if _has_gpu:
        out = cp.asnumpy(out)
    return out


def draw_env(
    envs,
    out,
    fg_colors,
    bg_color,
    size,
    bg_surface=None,
    rect_norm=None,
    bar_len_ratios=(1.0, 1.0),
    fade_alpha=0.0,
    circular=False,
    circular_params=None,
):
    """
    Internal function, draw a single frame (two frames for stereo) using cairo and save
    it to the `out` file as png. envs is a list of envelopes over channels, each env
    is a float[bars] representing the height of the envelope to draw. Each entry will
    be represented by a bar.
    """
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, *size)
    ctx = cairo.Context(surface)
    ctx.scale(*size)

    if bg_surface is not None:
        # Draw background image in device coordinates (ignore normalized scale)
        ctx.save()
        ctx.identity_matrix()
        ctx.set_source_surface(bg_surface, 0, 0)
        ctx.paint()
        ctx.restore()
    else:
        ctx.set_source_rgb(*bg_color)
        ctx.rectangle(0, 0, 1, 1)
        ctx.fill()

    # Constrain drawing to the requested rectangle
    if rect_norm is not None:
        rx, ry, rw, rh = rect_norm
        ctx.save()
        # Clip to rectangle to avoid drawing outside
        ctx.rectangle(rx, ry, rw, rh)
        ctx.clip()
        # Transform normalized drawing space [0,1]^2 into the rectangle
        ctx.translate(rx, ry)
        ctx.scale(rw, rh)

    K = len(envs)  # Number of waves to draw (waves are stacked vertically)
    T = len(envs[0])  # Number of time steps
    pad_ratio = 0.1  # spacing ratio between 2 bars
    width = 1.0 / (T * (1 + 2 * pad_ratio))
    pad = pad_ratio * width
    delta = 2 * pad + width

    top_ratio, bottom_ratio = bar_len_ratios

    if not circular:
        ctx.set_line_width(width)
        for step in range(T):
            for i in range(K):
                half = 0.5 * envs[i][step]  # (semi-)height of the bar
                half /= K  # as we stack K waves vertically
                midrule = (1 + 2 * i) / (2 * K)  # midrule of i-th wave
                col = fg_colors[i]
                if len(col) == 4:
                    r, g, b, a = col
                else:
                    r, g, b = col
                    a = 1.0
                ctx.set_source_rgba(r, g, b, a)
                # Top segment
                ctx.move_to(pad + step * delta, midrule)
                ctx.line_to(pad + step * delta, midrule - top_ratio * half)
                ctx.stroke()
                # Bottom segment
                ctx.set_source_rgba(r, g, b, 0.6 * a)
                ctx.move_to(pad + step * delta, midrule)
                ctx.line_to(pad + step * delta, midrule + bottom_ratio * half)
                ctx.stroke()
    else:
        # Circular (radial) layout
        # Center/radius parameters. Values are in normalized coordinates (0..1)
        cx, cy = 0.5, 0.5
        base_radius = 0.33
        amp_span = 0.05  # how far bars can extend inward/outward in total
        if isinstance(circular_params, dict):
            cx = float(circular_params.get("cx", cx))
            cy = float(circular_params.get("cy", cy))
            base_radius = float(circular_params.get("radius", base_radius))
            amp_span = float(circular_params.get("amp_span", amp_span))
        ring_thickness = amp_span / max(1, K)
        # Compensate for anisotropic scaling (width != height or non-square rect)
        # so that circles remain circles AND strokes have uniform thickness.
        scale_x_px = float(size[0]) * (rect_norm[2] if rect_norm is not None else 1.0)
        scale_y_px = float(size[1]) * (rect_norm[3] if rect_norm is not None else 1.0)
        aspect_comp = scale_x_px / max(1e-12, scale_y_px)
        # Temporarily rescale Y so user-space becomes isotropic for strokes
        ctx.save()
        ctx.scale(1.0, aspect_comp)
        # Line width comparable to linear width for visual density
        ctx.set_line_width(width)
        for step in range(T):
            # Start angle at -90 degrees (top) and go clockwise
            theta = -0.5 * math.pi + (2.0 * math.pi) * (step / float(T))
            ct = math.cos(theta)
            st = math.sin(theta)
            for i in range(K):
                half = 0.5 * envs[i][step]
                half /= K
                # Distribute channels around the configured base radius
                base_r_i = base_radius + (i - 0.5 * (K - 1)) * ring_thickness
                col = fg_colors[i]
                if len(col) == 4:
                    r, g, b, a = col
                else:
                    r, g, b = col
                    a = 1.0
                # Outward segment
                out_len = top_ratio * half * amp_span
                r0 = base_r_i
                r1 = base_r_i + out_len
                ctx.set_source_rgba(r, g, b, a)
                ctx.move_to(cx + r0 * ct, cy + r0 * st)
                ctx.line_to(cx + r1 * ct, cy + r1 * st)
                ctx.stroke()
                # Inward segment
                in_len = bottom_ratio * half * amp_span
                r0b = base_r_i
                r1b = base_r_i - in_len
                ctx.set_source_rgba(r, g, b, 0.6 * a)
                ctx.move_to(cx + r0b * ct, cy + r0b * st)
                ctx.line_to(cx + r1b * ct, cy + r1b * st)
                ctx.stroke()
        # Restore original transform (re-apply prior anisotropic scaling)
        ctx.restore()

    if rect_norm is not None:
        ctx.restore()

    # Fade overlay (video only): draw black rectangle over the whole frame
    if fade_alpha and fade_alpha > 0.0:
        ctx.set_source_rgba(0.0, 0.0, 0.0, float(fade_alpha))
        ctx.rectangle(0, 0, 1, 1)
        ctx.fill()

    surface.write_to_png(out)


def interpole(x1, y1, x2, y2, x):
    return y1 + (y2 - y1) * (x - x1) / (x2 - x1)


_render_state = {}


def _init_render_worker(
    envs,
    rate,
    bars,
    speed,
    smooth,
    fg_colors,
    bg_color,
    size,
    output_dir,
    pos_factor,
    bg_png_bytes,
    rect_norm,
    bar_len_ratios,
    total_frames,
    fade_in_frames,
    fade_out_frames,
    fade_easing,
    speaker_segments,
    speaker_segment_starts,
    speaker_color_map,
    seek_seconds,
    circular,
    speaker_layout_map,
    default_circular_params,
):
    global _render_state
    bg_surface = None
    if bg_png_bytes is not None:
        buf = BytesIO(bg_png_bytes)
        bg_surface = cairo.ImageSurface.create_from_png(buf)
    _render_state = {
        "envs": envs,
        "rate": rate,
        "bars": bars,
        "speed": speed,
        "smooth": smooth,
        "fg_colors": fg_colors,
        "bg_color": bg_color,
        "size": size,
        "output_dir": output_dir,
        "pos_factor": pos_factor,
        "bg_surface": bg_surface,
        "rect_norm": rect_norm,
        "bar_len_ratios": bar_len_ratios,
        "frames": total_frames,
        "fade_in_frames": fade_in_frames,
        "fade_out_frames": fade_out_frames,
        "fade_easing": fade_easing,
        "speaker_segments": speaker_segments,
        "speaker_segment_starts": speaker_segment_starts,
        "speaker_color_map": speaker_color_map,
        "seek_seconds": seek_seconds,
        "circular": circular,
        "speaker_layout_map": speaker_layout_map,
        "default_circular_params": default_circular_params,
    }


def _render_frame(idx):
    s = _render_state
    pos = idx * s["pos_factor"]
    off = int(pos)
    loc = pos - off
    denvs = []
    for env in s["envs"]:
        env1 = env[off * s["bars"] : (off + 1) * s["bars"]]
        env2 = env[(off + 1) * s["bars"] : (off + 2) * s["bars"]]
        # we want loud parts to be updated faster
        maxvol = math.log10(1e-4 + float(env2.max())) * 10
        speedup = _xp.clip(interpole(-6, 0.5, 0, 2, maxvol), 0.5, 2)
        w = sigmoid(s["speed"] * speedup * (loc - 0.5))
        denv = (1 - w) * env1 + w * env2
        denv *= s["smooth"]
        # Convert to NumPy if needed (for compatibility with Cairo)
        if _has_gpu and isinstance(denv, cp.ndarray):
            denv = cp.asnumpy(denv)
        denvs.append(denv)
    out_path = Path(s["output_dir"]) / f"{idx:06d}.png"

    # Compute video fade overlay alpha (0 -> no overlay, 1 -> full black)
    def _ease_linear(x):
        return x

    def _ease_elastic_in(x):
        if x == 0:
            return 0.0
        if x == 1:
            return 1.0
        c = (2 * math.pi) / 3.0
        return 1 - pow(2, 10 * (x - 1)) * math.cos((x * 10 - 10.75) * c)

    def _ease(x):
        if s.get("fade_easing") == "elastic":
            return _ease_elastic_in(x)
        return _ease_linear(x)

    fade_alpha = 0.0
    fi = s.get("fade_in_frames", 0) or 0
    fo = s.get("fade_out_frames", 0) or 0
    total = s.get("frames", 0) or 0
    if fi > 0 and idx < fi:
        t = max(0.0, min(1.0, idx / float(max(1, fi))))
        fade_alpha = max(fade_alpha, 1.0 - _ease(t))
    if fo > 0 and total > 0 and idx >= max(0, total - fo):
        t = max(0.0, min(1.0, (idx - (total - fo)) / float(max(1, fo))))
        fade_alpha = max(fade_alpha, _ease(t))

    # Determine per-frame foreground colors based on active speaker, if provided
    fg_colors_for_frame = s["fg_colors"]
    circular_params_for_frame = s.get("default_circular_params")
    segments = s.get("speaker_segments")
    starts = s.get("speaker_segment_starts")
    if segments and starts:
        t = (s.get("seek_seconds") or 0.0) + (idx / float(s["rate"]))
        pos = bisect.bisect_right(starts, t) - 1
        active_color = None
        active_layout = None
        cmap = s.get("speaker_color_map") or {}
        lmap = s.get("speaker_layout_map") or {}
        # Neutral color with alpha for transitions
        neutral_color = (1, 1, 1, 0.0)

        if 0 <= pos < len(segments):
            seg = segments[pos]
            # Inside a segment: use its speaker color
            if t < seg[1]:
                speaker = seg[2]
                active_color = cmap.get(speaker)
                active_layout = lmap.get(speaker)
            else:
                # In a gap after the segment at `pos` ended
                prev_speaker = seg[2]
                next_idx = pos + 1
                if next_idx < len(segments):
                    next_speaker = segments[next_idx][2]
                    if next_speaker == prev_speaker:
                        active_color = cmap.get(prev_speaker)
                        active_layout = lmap.get(prev_speaker)
                    else:
                        active_color = neutral_color
                else:
                    # No upcoming segment: carry forward last speaker
                    active_color = cmap.get(prev_speaker)
                    active_layout = lmap.get(prev_speaker)
        else:
            # Before the first segment: use neutral (unknown/transition)
            active_color = neutral_color

        if active_color is None:
            base = s["fg_colors"][0]
            active_color = (base[0], base[1], base[2], 1.0)
        if active_layout is not None:
            circular_params_for_frame = active_layout
        # Apply same color to all waves for this frame
        k = len(s["envs"])
        fg_colors_for_frame = tuple(active_color for _ in range(k))

    draw_env(
        denvs,
        out_path,
        fg_colors_for_frame,
        s["bg_color"],
        s["size"],
        s["bg_surface"],
        s["rect_norm"],
        s["bar_len_ratios"],
        fade_alpha=fade_alpha,
        circular=s.get("circular", False),
        circular_params=circular_params_for_frame,
    )
    return True


def visualize(
    audio,
    tmp,
    out,
    seek=None,
    duration=None,
    rate=60,
    bars=50,
    speed=4,
    time=0.4,
    oversample=3,
    fg_color=(0.2, 0.2, 0.2),
    fg_color2=(0.5, 0.3, 0.6),
    bg_color=(1, 1, 1),
    size=(400, 400),
    stereo=False,
    bg_image=None,
    jobs=None,
    rect=None,
    bar_ratio=(1.0, 1.0),
    inward=None,
    outward=None,
    fade_in=0.0,
    fade_out=0.0,
    fade_easing="linear",
    srtx=None,
    circular=False,
    circular_center=None,
    circular_amp_span=0.05,
    speaker_centers=None,
):
    """
    Generate the visualisation for the `audio` file, using a `tmp` folder and saving the final
    video in `out`.
    `seek` and `durations` gives the extract location if any.
    `rate` is the framerate of the output video.

    `bars` is the number of bars in the animation.
    `speed` is the base speed of transition. Depending on volume, actual speed will vary
        between 0.5 and 2 times it.
    `time` amount of audio shown at once on a frame.
    `oversample` higher values will lead to more frequent changes.
    `fg_color` is the rgb color to use for the foreground.
    `fg_color2` is the rgb color to use for the second wav if stereo is set.
    `bg_color` is the rgb color to use for the background.
    `bg_image` is an optional path to an image used as the background; overrides bg_color.
    `size` is the `(width, height)` in pixels to generate.
    `stereo` is whether to create 2 waves.
    """
    try:
        wav, sr = read_audio(audio, seek=seek, duration=duration)
    except (IOError, ValueError) as err:
        fatal(err)
        raise
    # wavs is a list of wav over channels
    wavs = []
    if stereo:
        assert wav.shape[0] == 2, "stereo requires stereo audio file"
        wavs.append(wav[0])
        wavs.append(wav[1])
    else:
        wav = wav.mean(0)
        wavs.append(wav)

    for i, wav in enumerate(wavs):
        wavs[i] = wav / wav.std()
        # Convert to NumPy if GPU was used (for envelope function compatibility)
        if _has_gpu and isinstance(wavs[i], cp.ndarray):
            wavs[i] = cp.asnumpy(wavs[i])

    window = int(sr * time / bars)
    stride = int(window / oversample)
    # envs is a list of env over channels
    envs = []
    for wav in wavs:
        env = envelope(wav, window, stride)
        env = np.pad(env, (bars // 2, 2 * bars))
        envs.append(env)

    duration = len(wavs[0]) / sr
    frames = int(rate * duration)
    smooth = _xp.hanning(bars)
    # Convert to NumPy for compatibility (will be used in _render_frame)
    if _has_gpu:
        smooth = cp.asnumpy(smooth)

    # Compute fade durations in frames
    fade_in_frames = int(max(0.0, float(fade_in)) * rate) if fade_in else 0
    fade_out_frames = int(max(0.0, float(fade_out)) * rate) if fade_out else 0

    # Prepare background image once and share PNG bytes with workers
    bg_png_bytes = None
    if bg_image is not None:
        try:
            img = Image.open(bg_image)
            img = img.convert("RGBA")
            # Cover-fit the image to target size while preserving aspect ratio
            img = ImageOps.fit(img, size, method=Image.LANCZOS)
            buf = BytesIO()
            img.save(buf, format="PNG")
            bg_png_bytes = buf.getvalue()
        except Exception as err:
            fatal(f"Failed to load background image '{bg_image}': {err}")
            raise

    pos_factor = (sr / rate) / stride / bars

    # Allow direct inward/outward control to override bar_ratio
    if inward is not None or outward is not None:
        top = float(outward) if outward is not None else float(bar_ratio[0])
        bottom = float(inward) if inward is not None else float(bar_ratio[1])
        bar_ratio = (top, bottom)

    # Normalize rect to [0,1] relative coordinates if provided
    rect_norm = None
    if rect is not None:
        try:
            rx, ry, rw, rh = rect
        except Exception:
            fatal("--rect requires four numbers: x y w h")
            raise
        if rw <= 0 or rh <= 0:
            fatal("rect width and height must be positive")
            raise ValueError("Invalid rect size")
        W, H = size
        rect_norm = (rx / float(W), ry / float(H), rw / float(W), rh / float(H))
        # Clamp to [0,1]
        rect_norm = tuple(max(0.0, min(1.0, v)) for v in rect_norm)

    if jobs is None:
        jobs = os.cpu_count() or 1

    # Optional: parse SRTX speaker segments and build color map
    speaker_segments = None
    speaker_segment_starts = None
    speaker_color_map = None
    if srtx is not None:
        try:
            speaker_segments = parse_srtx_segments(Path(srtx))
            if speaker_segments:
                speaker_segment_starts = [seg[0] for seg in speaker_segments]
                speaker_color_map = build_speaker_color_map(
                    speaker_segments, base_colors=(fg_color, fg_color2)
                )
        except Exception as err:
            fatal(f"Failed to parse SRTX file '{srtx}': {err}")
            raise

    # Prepare circular speaker layout map (normalized)
    default_circular_params = None
    speaker_layout_map = None
    if circular:
        W, H = size
        # Normalize rect origin if drawing inside a sub-rectangle
        rx = ry = 0.0
        rw = rh = 1.0
        if rect_norm is not None:
            rx, ry, rw, rh = rect_norm

        def _norm_xy(x_px, y_px):
            return (
                rx + (float(x_px) / float(W)) * rw,
                ry + (float(y_px) / float(H)) * rh,
            )

        if circular_center is not None:
            try:
                cx_px, cy_px, radius_px = circular_center
                cx_n, cy_n = _norm_xy(cx_px, cy_px)
                # Radius: use min dimension for normalization and scale by rect
                r_n = (float(radius_px) / float(min(W, H))) * min(rw, rh)
                default_circular_params = {
                    "cx": cx_n,
                    "cy": cy_n,
                    "radius": r_n,
                    "amp_span": float(circular_amp_span),
                }
            except Exception:
                fatal("--circular-center requires three numbers: X Y R (pixels)")
                raise
        else:
            default_circular_params = {
                "cx": rx + 0.5 * rw,
                "cy": ry + 0.5 * rh,
                "radius": 0.33 * min(rw, rh),
                "amp_span": float(circular_amp_span),
            }

        if speaker_centers:
            speaker_layout_map = {}
            for label, (sx, sy, sr) in speaker_centers.items():
                cx_n, cy_n = _norm_xy(sx, sy)
                r_n = (float(sr) / float(min(W, H))) * min(rw, rh)
                speaker_layout_map[label] = {
                    "cx": cx_n,
                    "cy": cy_n,
                    "radius": r_n,
                    "amp_span": float(circular_amp_span),
                }

    if _has_gpu:
        print("GPU acceleration enabled (CuPy)")
    else:
        print("GPU acceleration not available (falling back to CPU)")
    print(f"Rendering the frames with {jobs} worker(s)...")
    if jobs == 1:
        for idx in tqdm.tqdm(range(frames), unit=" frames", ncols=80):
            # Use the same worker code path to keep behavior consistent
            _init_render_worker(
                envs,
                rate,
                bars,
                speed,
                smooth,
                (fg_color, fg_color2),
                bg_color,
                size,
                str(tmp),
                pos_factor,
                bg_png_bytes,
                rect_norm,
                bar_ratio,
                frames,
                fade_in_frames,
                fade_out_frames,
                fade_easing,
                speaker_segments,
                speaker_segment_starts,
                speaker_color_map,
                seek or 0.0,
                circular,
                speaker_layout_map,
                default_circular_params,
            )
            _render_frame(idx)
    else:
        with ProcessPoolExecutor(
            max_workers=jobs,
            initializer=_init_render_worker,
            initargs=(
                envs,
                rate,
                bars,
                speed,
                smooth,
                (fg_color, fg_color2),
                bg_color,
                size,
                str(tmp),
                pos_factor,
                bg_png_bytes,
                rect_norm,
                bar_ratio,
                frames,
                fade_in_frames,
                fade_out_frames,
                fade_easing,
                speaker_segments,
                speaker_segment_starts,
                speaker_color_map,
                seek or 0.0,
                circular,
                speaker_layout_map,
                default_circular_params,
            ),
        ) as ex:
            list(
                tqdm.tqdm(
                    ex.map(_render_frame, range(frames)),
                    total=frames,
                    unit=" frames",
                    ncols=80,
                )
            )

    audio_cmd = []
    if seek is not None:
        audio_cmd += ["-ss", str(seek)]
    audio_cmd += ["-i", audio.resolve()]
    if duration is not None:
        audio_cmd += ["-t", str(duration)]
    print("Encoding the animation video... ")
    # Detect GPU-accelerated encoding support (check once)
    video_codec = "libx264"  # Default CPU encoder
    gpu_encoder = None

    try:
        proc = sp.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            encoders_output = proc.stdout
            # Check for NVIDIA NVENC (CUDA) - highest priority
            if "h264_nvenc" in encoders_output:
                video_codec = "h264_nvenc"
                gpu_encoder = "NVENC"
            elif "hevc_nvenc" in encoders_output:
                video_codec = "hevc_nvenc"
                gpu_encoder = "NVENC"
            # Check for macOS VideoToolbox (if NVENC not available)
            elif "h264_videotoolbox" in encoders_output:
                video_codec = "h264_videotoolbox"
                gpu_encoder = "VideoToolbox"
            # Check for Intel Quick Sync (if others not available)
            elif "h264_qsv" in encoders_output:
                video_codec = "h264_qsv"
                gpu_encoder = "Quick Sync"
    except (sp.TimeoutExpired, FileNotFoundError):
        pass

    if gpu_encoder:
        print(f"Using GPU-accelerated encoding: {gpu_encoder} ({video_codec})")
    else:
        print("Using CPU encoding (libx264)")

    # Build encoding command
    encoding_args = [
        "-c:v",
        video_codec,
    ]

    # Add encoder-specific parameters
    if video_codec == "h264_nvenc":
        encoding_args.extend(
            [
                "-preset",
                "p4",  # Fast preset
                "-rc",
                "vbr",
                "-cq",
                "20",
                "-b:v",
                "0",  # Let VBR handle bitrate
            ]
        )
    elif video_codec == "h264_videotoolbox":
        encoding_args.extend(
            [
                "-allow_sw",
                "1",
                "-b:v",
                "8000k",
                "-realtime",
                "1",
            ]
        )
    elif video_codec == "h264_qsv":
        encoding_args.extend(
            [
                "-preset",
                "fast",
                "-global_quality",
                "20",
            ]
        )
    else:  # libx264
        encoding_args.extend(
            [
                "-crf",
                "20",
            ]
        )

    encoding_args.extend(
        [
            "-pix_fmt",
            "yuv420p",
            # Ensure YouTube-friendly audio and MP4 layout
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            out.resolve(),
        ]
    )

    # https://hamelot.io/visualization/using-ffmpeg-to-convert-a-set-of-images-into-a-video/
    sp.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "panic",
            "-r",
            str(rate),
            "-f",
            "image2",
            "-s",
            f"{size[0]}x{size[1]}",
            "-i",
            "%06d.png",
        ]
        + audio_cmd
        + encoding_args,
        check=True,
        cwd=tmp,
    )


def parse_color(colorstr):
    """
    Given a comma separated rgb(a) colors, returns a 4-tuple of float.
    """
    try:
        r, g, b = [float(i) for i in colorstr.split(",")]
        return r, g, b
    except ValueError:
        fatal(
            "Format for color is 3 floats separated by commas 0.xx,0.xx,0.xx, rgb order"
        )
        raise


def _parse_timestamp(ts):
    m = re.match(r"^(\d{2}):(\d{2}):(\d{2}),(\d{3})$", ts.strip())
    if not m:
        raise ValueError(f"Invalid timestamp: {ts}")
    hh, mm, ss, ms = [int(x) for x in m.groups()]
    return 3600 * hh + 60 * mm + ss + ms / 1000.0


def parse_srtx_segments(path):
    """
    Parse a simple SRTX/SRT-like file and return a list of (start, end, speaker_label).
    Assumes that each block contains:
      index line (ignored), timecode line, speaker line, then text lines.
    """
    text = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
    segments = []
    i = 0
    time_re = re.compile(
        r"^(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})$"
    )
    while i < len(text):
        line = text[i].strip()
        # Skip empty lines and numeric indices
        if not line or line.isdigit():
            i += 1
            continue
        m = time_re.match(line)
        if not m:
            i += 1
            continue
        start_s = _parse_timestamp(m.group(1))
        end_s = _parse_timestamp(m.group(2))
        # Next non-empty line is assumed to be the speaker label
        speaker = "Unknown"
        j = i + 1
        while j < len(text) and not text[j].strip():
            j += 1
        if j < len(text):
            speaker = text[j].strip()
        segments.append((start_s, end_s, speaker))
        # advance to next blank line or next block
        i = j + 1
        # Skip until a blank line to move to next block boundary
        while i < len(text) and text[i].strip():
            i += 1
    # Sort and optionally coalesce adjacent segments with same speaker
    segments.sort(key=lambda x: x[0])
    merged = []
    for seg in segments:
        if not merged:
            merged.append(list(seg))
        else:
            last = merged[-1]
            if seg[2] == last[2] and abs(seg[0] - last[1]) < 1e-6:
                last[1] = seg[1]
            else:
                merged.append(list(seg))
    return [(s, e, spk) for s, e, spk in merged]


def _clamp01(x):
    return max(0.0, min(1.0, float(x)))


def build_speaker_color_map(segments, base_colors=((0.2, 0.2, 0.2), (0.5, 0.3, 0.6))):
    """
    Build a mapping speaker_label -> (r,g,b) in [0,1].
    - If label contains a number (e.g., "Speaker 1"), map 1->base[0], 2->base[1].
    - Additional speakers get procedurally generated distinct colors.
    """
    labels_in_order = []
    seen = set()
    for _, _, label in segments:
        if label not in seen:
            seen.add(label)
            labels_in_order.append(label)

    cmap = {}
    # First, try to assign numeric speakers to base colors
    number_re = re.compile(r"(?:^|\b)(?:Speaker\s*)?(\d+)(?:\b|$)", re.IGNORECASE)
    for label in labels_in_order:
        m = number_re.search(label)
        idx = int(m.group(1)) - 1 if m else None
        if idx is not None and 0 <= idx < len(base_colors):
            cmap[label] = tuple(_clamp01(c) for c in base_colors[idx])

    # Assign remaining labels new colors
    remaining = [label_name for label_name in labels_in_order if label_name not in cmap]
    # Generate hues spaced around the wheel, avoiding colors too close to base colors
    total_needed = len(remaining)
    for k, label in enumerate(remaining):
        h = (k / max(1, total_needed)) % 1.0
        s = 0.6
        v = 0.9
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        cmap[label] = (r, g, b)
    return cmap


def main():
    parser = argparse.ArgumentParser(
        "seewav", description="Generate a nice mp4 animation from an audio file."
    )
    parser.add_argument("-r", "--rate", type=int, default=60, help="Video framerate.")
    parser.add_argument(
        "--stereo", action="store_true", help="Create 2 waveforms for stereo files."
    )
    parser.add_argument(
        "-c",
        "--color",
        default=[0.03, 0.6, 0.3],
        type=parse_color,
        dest="color",
        help="Color of the bars as `r,g,b` in [0, 1].",
    )
    parser.add_argument(
        "-c2",
        "--color2",
        default=[0.5, 0.3, 0.6],
        type=parse_color,
        dest="color2",
        help="Color of the second waveform as `r,g,b` in [0, 1] (for stereo).",
    )
    parser.add_argument(
        "--white", action="store_true", help="Use white background. Default is black."
    )
    parser.add_argument(
        "-B", "--bars", type=int, default=50, help="Number of bars on the video at once"
    )
    parser.add_argument(
        "-O",
        "--oversample",
        type=float,
        default=4,
        help="Lower values will feel less reactive.",
    )
    parser.add_argument(
        "-T",
        "--time",
        type=float,
        default=0.4,
        help="Amount of audio shown at once on a frame.",
    )
    parser.add_argument(
        "-S",
        "--speed",
        type=float,
        default=4,
        help="Higher values means faster transitions between frames.",
    )
    parser.add_argument(
        "-W", "--width", type=int, default=480, help="width in pixels of the animation"
    )
    parser.add_argument(
        "-H",
        "--height",
        type=int,
        default=300,
        help="height in pixels of the animation",
    )
    parser.add_argument(
        "-s", "--seek", type=float, help="Seek to time in seconds in video."
    )
    parser.add_argument(
        "-d", "--duration", type=float, help="Duration in seconds from seek time."
    )
    parser.add_argument("audio", type=Path, help="Path to audio file")
    parser.add_argument(
        "out",
        type=Path,
        nargs="?",
        default=Path("out.mp4"),
        help="Path to output file. Default is ./out.mp4",
    )
    parser.add_argument(
        "--bg-image",
        dest="bg_image",
        type=Path,
        help="Path to a background image file. If set, bars are drawn over it.",
    )
    parser.add_argument(
        "--rect",
        metavar=("X", "Y", "W", "H"),
        type=float,
        nargs=4,
        help="Rectangle in pixels where waveform is drawn: X Y W H",
    )
    parser.add_argument(
        "--bar-ratio",
        metavar=("TOP", "BOTTOM"),
        type=float,
        nargs=2,
        default=(1.0, 1.0),
        help="Length ratios for top and bottom segments, e.g. 1 0.5",
    )
    parser.add_argument(
        "--inward",
        type=float,
        help="Override inward segment ratio (BOTTOM).",
    )
    parser.add_argument(
        "--outward",
        type=float,
        help="Override outward segment ratio (TOP).",
    )
    parser.add_argument(
        "--fade-in",
        type=float,
        default=0.0,
        help="Fade-in duration in seconds (video fades from black).",
    )
    parser.add_argument(
        "--fade-out",
        type=float,
        default=0.0,
        help="Fade-out duration in seconds (video fades to black).",
    )
    parser.add_argument(
        "--fade-easing",
        type=str,
        choices=["linear", "elastic"],
        default="linear",
        help="Fade easing function for video overlay.",
    )
    parser.add_argument(
        "--srtx",
        dest="srtx",
        type=Path,
        help="Path to SRT/SRTX subtitle file with speaker labels used to colorize bars.",
    )
    parser.add_argument(
        "--circular",
        action="store_true",
        help="Draw bars in a circular (radial) layout instead of linear.",
    )
    parser.add_argument(
        "--circular-center",
        metavar=("X", "Y", "RADIUS"),
        type=float,
        nargs=3,
        help="Default circular center and radius (pixels).",
    )
    parser.add_argument(
        "--circular-amp-span",
        type=float,
        default=0.30,
        help="Amplitude span for circular bars, as a fraction of min(width,height).",
    )
    parser.add_argument(
        "--speaker-center",
        metavar=("LABEL", "X", "Y", "RADIUS"),
        nargs=4,
        action="append",
        help="Map a speaker LABEL to a circular center X Y and RADIUS (pixels).",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        visualize(
            args.audio,
            Path(tmp),
            args.out,
            seek=args.seek,
            duration=args.duration,
            rate=args.rate,
            bars=args.bars,
            speed=args.speed,
            oversample=args.oversample,
            time=args.time,
            fg_color=args.color,
            fg_color2=args.color2,
            bg_color=[1.0 * bool(args.white)] * 3,
            size=(args.width, args.height),
            stereo=args.stereo,
            bg_image=args.bg_image,
            rect=tuple(args.rect) if args.rect is not None else None,
            bar_ratio=tuple(args.bar_ratio)
            if args.bar_ratio is not None
            else (1.0, 1.0),
            inward=args.inward,
            outward=args.outward,
            fade_in=args.fade_in,
            fade_out=args.fade_out,
            fade_easing=args.fade_easing,
            srtx=args.srtx,
            circular=bool(args.circular),
            circular_center=tuple(args.circular_center)
            if args.circular_center
            else None,
            circular_amp_span=float(args.circular_amp_span),
            speaker_centers={
                str(lbl): (float(x), float(y), float(r))
                for (lbl, x, y, r) in (args.speaker_center or [])
            }
            if args.speaker_center
            else None,
        )


if __name__ == "__main__":
    _is_main = True
    main()
