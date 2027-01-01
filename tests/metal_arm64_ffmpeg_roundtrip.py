"""Exercise the seven configured FFmpeg libraries built by check_metal_ffmpeg.py."""
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

if (len(sys.argv) not in (4, 5) or sys.argv[4:] not in ([], ["--native-pp"])
        or platform.machine() != "arm64" or sys.platform != "darwin"):
    raise SystemExit("usage on Apple Silicon: metal_arm64_ffmpeg_roundtrip.py GPUCC SOURCE ARCHIVE_DIR [--native-pp]")

cc, root, archives = (Path(arg).resolve() for arg in sys.argv[1:4])
clang = ["clang", "-target", "arm64-apple-macos11", "-O1"]
libs = ["lib"+s for s in "avdevice avfilter avformat avcodec swresample swscale avutil".split()]
frameworks = ["-framework", "CoreFoundation", "-framework", "CoreVideo", "-framework", "CoreMedia"]

# FFV1 has no reordering or delay with single-threaded encoding and decoding.
# A horizontal flip has an exact analytic reference for each visible sample.
program = r"""
#include <stdint.h>
#include <stdio.h>
#include "libavdevice/avdevice.h"
#include "libavfilter/avfilter.h"
#include "libavfilter/buffersink.h"
#include "libavfilter/buffersrc.h"
#include "libavformat/avformat.h"
#include "libavcodec/avcodec.h"
#include "libswscale/swscale.h"
#include "libswresample/swresample.h"
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"failed at line %d\n",__LINE__); return 1; } } while (0)
enum { width=128, height=80, frames=16 };
static uint8_t sample(int n,int p,int x,int y) {
    return n*17 + p*53 + x*7 + y*11 + (x ^ (n+y))*(p+1);
}
static int image(AVFrame *f, int n, int check) {
    CHECK(f->width==width && f->height==height && f->format==AV_PIX_FMT_YUV420P);
    for (int p=0; p<3; ++p) {
        int w = width >> (p!=0), h = height >> (p!=0);
        for (int y=0; y<h; ++y) {
            uint8_t *row = f->data[p]+y*f->linesize[p];
            for (int x=0; x<w; ++x) {
                if (check) {
                    CHECK(row[x]==sample(n,p,w-1-x,y));
                } else row[x]=sample(n,p,x,y);
            }
        }
    }
    return 0;
}
static int encode(void) {
    AVFormatContext *out = NULL;
    AVFilterGraph *graph = avfilter_graph_alloc();
    AVFilterContext *src=NULL, *flip=NULL, *sink=NULL;
    CHECK(graph);
    graph->nb_threads=1;
    CHECK(avfilter_graph_create_filter(&src,avfilter_get_by_name("buffer"),"src",
          "video_size=128x80:pix_fmt=yuv420p:time_base=1/25:pixel_aspect=1/1",NULL,graph)==0);
    CHECK(avfilter_graph_create_filter(&flip,avfilter_get_by_name("hflip"),"flip",NULL,NULL,graph)==0);
    CHECK(avfilter_graph_create_filter(&sink,avfilter_get_by_name("buffersink"),"sink",NULL,NULL,graph)==0);
    CHECK(!avfilter_link(src,0,flip,0) && !avfilter_link(flip,0,sink,0));
    CHECK(!avfilter_graph_config(graph,NULL));
    CHECK(!avformat_alloc_output_context2(&out,NULL,"matroska","video.mkv"));
    out->flags |= AVFMT_FLAG_BITEXACT;
    AVStream *stream=avformat_new_stream(out,NULL);
    const AVCodec *codec=avcodec_find_encoder(AV_CODEC_ID_FFV1);
    CHECK(stream && codec);
    AVCodecContext *enc=avcodec_alloc_context3(codec);
    CHECK(enc);
    enc->width=width;
    enc->height=height;
    enc->pix_fmt=AV_PIX_FMT_YUV420P;
    enc->time_base.num=1;
    enc->time_base.den=25;
    enc->thread_count=1;
    enc->flags |= AV_CODEC_FLAG_BITEXACT | AV_CODEC_FLAG_GLOBAL_HEADER;
    CHECK(!avcodec_open2(enc,codec,NULL));
    stream->time_base=enc->time_base;
    CHECK(!avcodec_parameters_from_context(stream->codecpar,enc));
    CHECK(!avio_open(&out->pb,"video.mkv",AVIO_FLAG_WRITE));
    CHECK(!avformat_write_header(out,NULL));
    AVFrame *input=av_frame_alloc(), *filtered=av_frame_alloc();
    AVPacket *pkt=av_packet_alloc();
    CHECK(input && filtered && pkt);
    for (int n=0; n<frames; ++n) {
        input->width=width;
        input->height=height;
        input->format=enc->pix_fmt;
        input->pts=n;
        CHECK(!av_frame_get_buffer(input,32));
        CHECK(!image(input,n,0));
        CHECK(!av_buffersrc_add_frame_flags(src,input,0));
        CHECK(!av_buffersink_get_frame(sink,filtered));
        CHECK(!image(filtered,n,1));
        CHECK(!avcodec_send_frame(enc,filtered));
        av_frame_unref(filtered);
        CHECK(!avcodec_receive_packet(enc,pkt));
        pkt->duration=1;
        av_packet_rescale_ts(pkt,enc->time_base,stream->time_base);
        CHECK(!av_interleaved_write_frame(out,pkt));
    }
    CHECK(!avcodec_send_frame(enc,NULL) && avcodec_receive_packet(enc,pkt)==AVERROR_EOF);
    CHECK(!av_write_trailer(out) && !avio_closep(&out->pb));
    av_packet_free(&pkt);
    av_frame_free(&input);
    av_frame_free(&filtered);
    avfilter_graph_free(&graph);
    avcodec_free_context(&enc);
    avformat_free_context(out);
    return 0;
}
static int decode(void) {
    AVFormatContext *in=NULL;
    CHECK(!avformat_open_input(&in,"video.mkv",NULL,NULL));
    CHECK(avformat_find_stream_info(in,NULL)>=0 && in->nb_streams==1);
    AVStream *stream=in->streams[0];
    CHECK(stream->codecpar->codec_id==AV_CODEC_ID_FFV1);
    const AVCodec *codec=avcodec_find_decoder(AV_CODEC_ID_FFV1);
    AVCodecContext *dec=avcodec_alloc_context3(codec);
    CHECK(codec && dec && !avcodec_parameters_to_context(dec,stream->codecpar));
    dec->thread_count=1;
    CHECK(!avcodec_open2(dec,codec,NULL));
    AVFrame *f=av_frame_alloc();
    AVPacket *pkt=av_packet_alloc();
    CHECK(f && pkt);
    for (int n=0; n<frames; ++n) {
        CHECK(!av_read_frame(in,pkt) && pkt->stream_index==0);
        CHECK(pkt->pts==av_rescale_q(n,(AVRational){1,25},stream->time_base));
        CHECK(!avcodec_send_packet(dec,pkt));
        av_packet_unref(pkt);
        CHECK(!avcodec_receive_frame(dec,f) && !image(f,n,1));
        av_frame_unref(f);
    }
    CHECK(av_read_frame(in,pkt)==AVERROR_EOF);
    CHECK(!avcodec_send_packet(dec,NULL) && avcodec_receive_frame(dec,f)==AVERROR_EOF);
    av_packet_free(&pkt);
    av_frame_free(&f);
    avcodec_free_context(&dec);
    avformat_close_input(&in);
    return 0;
}
int main(void) {
    avdevice_register_all();
    CHECK(avdevice_version() && swscale_version() && swresample_version());
    CHECK(!encode());
    CHECK(!decode());
    return 0;
}
"""
with tempfile.TemporaryDirectory() as directory:
    work = Path(directory)
    (work / "roundtrip.c").write_text(program)
    include = "-I"+str(root)
    subprocess.run([*clang, include, "-c", "roundtrip.c", "-o", "clang.o"], cwd=work, check=True)
    result = subprocess.check_output([cc, "--check", "--target=arm64-darwin", "-std=gnu17",
                                      *sys.argv[4:], include, "roundtrip.c", "-o", "gpucc.o"],
                                     cwd=work, text=True, timeout=120)
    stats = dict(x.split("=", 1) for x in result.split() if "=" in x)
    assert int(stats["functions"]) >= 4 and stats["functions"] == stats["gpu_parsed"]
    print("GPU driver functions", stats["gpu_parsed"], flush=True)
    reference = None
    for driver, library in [("clang","clang"), ("gpucc","clang"), ("clang","gpucc"), ("gpucc","gpucc")]:
        paths = [(root / lib if library=="clang" else archives) / (lib+".a") for lib in libs]
        if driver == library == "gpucc":
            report = subprocess.check_output([cc, "--check", "--target=arm64-darwin", "-std=gnu17",
                                              *sys.argv[4:], include, "roundtrip.c", "-Wl,-dead_strip",
                                              *paths, *frameworks, "-o", "roundtrip"],
                                             cwd=work, text=True, timeout=120)
            direct = dict(x.split("=", 1) for x in report.split() if "=" in x)
            assert direct["gpu_parsed"] == stats["functions"] and int(direct["link_inputs"]) == len(paths)
            print("Driver link", direct["link_ms"], "ms", flush=True)
        else:
            subprocess.run([*clang, "-Wl,-dead_strip", driver+".o", *paths, *frameworks, "-o", "roundtrip"],
                           cwd=work, check=True, timeout=120)
        output = work / "video.mkv"
        output.unlink(missing_ok=True)
        subprocess.run([work / "roundtrip"], cwd=work, check=True, timeout=120)
        data = output.read_bytes()
        if reference is None:
            reference = data
        assert data and data == reference, (driver, library, len(data), len(reference))
        print(driver, "caller,", library, "libraries,", len(data), "identical Matroska bytes", flush=True)
