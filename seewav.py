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

import cairo
import numpy as np
import tqdm
from PIL import Image, ImageOps
import os
from concurrent.futures import ProcessPoolExecutor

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
    return wav.reshape(-1, channels).T, samplerate


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def envelope(wav, window, stride):
    """
    Extract the envelope of the waveform `wav` (float[samples]), using average pooling
    with `window` samples and the given `stride`.
    """
    # Vectorized average pooling using convolution and striding
    padded = np.pad(wav, window // 2)
    positive = np.maximum(padded, 0.0)
    kernel = np.ones(window, dtype=positive.dtype) / float(window)
    averaged = np.convolve(positive, kernel, mode="valid")
    # Match the original number of steps produced by the Python loop
    total_steps = (len(padded) - window) // stride
    averaged = averaged[: total_steps * stride : stride]
    # Apply compressor
    out = 1.9 * (sigmoid(2.5 * averaged) - 0.5)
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
    T = len(envs[0])  # Numbert of time steps
    pad_ratio = 0.1  # spacing ratio between 2 bars
    width = 1.0 / (T * (1 + 2 * pad_ratio))
    pad = pad_ratio * width
    delta = 2 * pad + width

    top_ratio, bottom_ratio = bar_len_ratios

    ctx.set_line_width(width)
    for step in range(T):
        for i in range(K):
            half = 0.5 * envs[i][step]  # (semi-)height of the bar
            half /= K  # as we stack K waves vertically
            midrule = (1 + 2 * i) / (2 * K)  # midrule of i-th wave
            ctx.set_source_rgb(*fg_colors[i])
            # Top segment
            ctx.move_to(pad + step * delta, midrule)
            ctx.line_to(pad + step * delta, midrule - top_ratio * half)
            ctx.stroke()
            # Bottom segment
            ctx.set_source_rgba(*fg_colors[i], 0.6)
            ctx.move_to(pad + step * delta, midrule)
            ctx.line_to(pad + step * delta, midrule + bottom_ratio * half)
            ctx.stroke()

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
        speedup = np.clip(interpole(-6, 0.5, 0, 2, maxvol), 0.5, 2)
        w = sigmoid(s["speed"] * speedup * (loc - 0.5))
        denv = (1 - w) * env1 + w * env2
        denv *= s["smooth"]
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

    draw_env(
        denvs,
        out_path,
        s["fg_colors"],
        s["bg_color"],
        s["size"],
        s["bg_surface"],
        s["rect_norm"],
        s["bar_len_ratios"],
        fade_alpha=fade_alpha,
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
    fade_in=0.0,
    fade_out=0.0,
    fade_easing="linear",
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
    smooth = np.hanning(bars)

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
        + [
            "-c:v",
            "libx264",
            "-crf",
            "10",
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
        ],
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
            fade_in=args.fade_in,
            fade_out=args.fade_out,
            fade_easing=args.fade_easing,
        )


if __name__ == "__main__":
    _is_main = True
    main()
