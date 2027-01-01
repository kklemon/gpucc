"""Cross-link FFmpeg 7.1 CLI programs with seven Darwin libraries, then run them."""
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

if len(sys.argv) != 4 or sys.platform != "darwin" or platform.machine() != "arm64":
    raise SystemExit("usage on Apple Silicon: metal_arm64_fftools.py GPUCC SOURCE ARCHIVE_DIR")

cc, root, built = (Path(name).resolve() for name in sys.argv[1:])
libraries = ["lib"+name for name in "avdevice avfilter avformat avcodec swresample swscale avutil".split()]
frameworks = ["-framework", "CoreFoundation", "-framework", "CoreVideo", "-framework", "CoreMedia"]
common = ["cmdutils", "opt_common"]
modules = {
    "ffmpeg": common + ["ffmpeg", "ffmpeg_dec", "ffmpeg_demux", "ffmpeg_enc", "ffmpeg_filter",
                        "ffmpeg_hw", "ffmpeg_mux", "ffmpeg_mux_init", "ffmpeg_opt", "ffmpeg_sched",
                        "objpool", "sync_queue", "thread_queue"],
    "ffprobe": common + ["ffprobe"],
}


def run(*args):
    return subprocess.check_output(args, cwd=work, timeout=90)


def link(name, tools, libs):
    if tools == libs == root:
        return root / name
    output = work / name
    objects = [tools / "fftools" / (stem+".o") for stem in modules[name]]
    archives = [(libs / lib if libs == root else libs) / (lib+".a") for lib in libraries]
    report = run(cc, "--target=arm64-darwin", "--link", *objects, *archives, *frameworks,
                 "-lm", "-pthread", "-Wl,-dead_strip", "-o", output).decode()
    stats = dict(x.split("=", 1) for x in report.split() if "=" in x)
    assert int(stats["link_inputs"]) == len(objects)+len(archives)
    assert stats["units"] == stats["gpu_parsed"] == stats["metal_submits"] == "0"
    return output


# Independent reference for the two flips on all three planes, including chroma.
def video():
    for n in range(frames):
        for i, (w, h) in enumerate([(width,height), (width//2,height//2), (width//2,height//2)]):
            yield bytes((x*x + 3*y + n*11 + i*43 + ((x*y+n) >> 3)) & 255
                        for y in range(h) for x in range(w))


width, height, frames = 160, 96, 24
with tempfile.TemporaryDirectory() as d:
    work = Path(d)
    raw = b"".join(video())
    (work / "sample.yuv").write_bytes(raw)
    pcm = b"".join((((n*13) ^ (n*n>>9)) & 65535).to_bytes(2, "little") for n in range(2*48000))
    (work / "sample.pcm").write_bytes(pcm)
    codecs = {}
    expected = b"".join(plane[::-1] for plane in video())
    reference = None
    for tools, libs in [(root, root), (built, root), (root, built), (built, built)]:
        caller, library = ("Clang" if path == root else "gpucc" for path in (tools, libs))
        print(caller, "programs,", library, "libraries", flush=True)
        ffmpeg = link("ffmpeg", tools, libs)
        ffprobe = link("ffprobe", tools, libs)
        buildconf = run(ffmpeg, "-hide_banner", "-buildconf")
        assert b"--disable-network" in buildconf
        opts = ["-nostdin", "-hide_banner", "-v", "error", "-y", "-threads", "1", "-filter_threads", "1"]
        run(ffmpeg, *opts, "-f", "rawvideo", "-pixel_format", "yuv420p", "-video_size",
            f"{width}x{height}", "-framerate", "24", "-i", "sample.yuv", "-vf", "hflip,vflip",
            "-c:v", "ffv1", "-threads", "1", "-flags", "+bitexact", "-fflags", "+bitexact", "test.mkv")
        data = (work / "test.mkv").read_bytes()
        probe = run(ffprobe, "-v", "error", "-count_frames", "-show_entries",
                    "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_read_frames",
                    "-of", "json", "test.mkv")
        assert json.loads(probe)["streams"] == [dict(codec_name="ffv1", width=width, height=height,
                                                        pix_fmt="yuv420p", r_frame_rate="24/1",
                                                        nb_read_frames=str(frames))]
        decoded = run(ffmpeg, *opts, "-i", "test.mkv", "-threads", "1", "-f", "rawvideo", "pipe:1")
        assert decoded == expected, (caller, library, len(decoded))
        result = (buildconf, data, probe)
        if reference is None:
            reference = result
        assert result == reference
        print(frames, "frames,", len(data), "container bytes,", len(decoded), "decoded bytes matched", flush=True)
        for codec in ["utvideo", "mpeg2video", "mpeg4", "flac", "alac", "wavpack"]:
            audio = codec in ("flac", "alac", "wavpack")
            media = codec+".mkv"
            if audio:
                source = ["-f", "s16le", "-ar", "48000", "-ac", "2", "-i", "sample.pcm", "-c:a", codec]
            else:
                source = ["-f", "rawvideo", "-pixel_format", "yuv420p", "-video_size",
                          f"{width}x{height}", "-framerate", "24", "-i", "sample.yuv", "-c:v", codec]
            run(ffmpeg, *opts, *source, "-threads", "1", "-flags", "+bitexact", "-fflags", "+bitexact", media)
            packed = (work / media).read_bytes()
            samples = run(ffmpeg, *opts, "-i", media, "-threads", "1", "-f",
                          "s16le" if audio else "rawvideo", "pipe:1")
            if audio:
                assert samples == pcm, (caller, library, codec, len(samples))
            elif codec == "utvideo":
                assert samples == raw, (caller, library, codec, len(samples))
            else:
                assert len(samples) == len(raw)
            encoded, decoded_ref = codecs.setdefault(codec, (packed, samples))
            assert packed and packed == encoded and samples == decoded_ref, (caller, library, codec)
            print(codec, len(packed), "encoded bytes,", len(samples), "decoded bytes matched", flush=True)
