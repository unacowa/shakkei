// Low-latency H.264: x264 to encode, libavcodec to decode. One picture in, one picture out: no
// lookahead, no frame threads, no B-frames. Windows and screens are full range BT.709; cameras are
// BT.601.
#include <libavcodec/avcodec.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct planes {
    const uint8_t *data[3];
    int stride[3];
    int half_chroma; // 4:2:0 instead of 4:4:4
    int chroma_step; // bytes from one value of a chroma plane to the next
};

#ifdef SHAKKEI_H264_ENCODER
#include <x264.h>

struct shakkei_h264_enc {
    x264_t *x264;
    x264_param_t param;
    int64_t pts;
};

struct shakkei_h264_enc *shakkei_h264_enc_open(int width, int height, int threads, int compact,
                                         int half_chroma) {
    struct shakkei_h264_enc *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    x264_param_t *p = &e->param;
    if (x264_param_default_preset(p, "ultrafast", "zerolatency") < 0) goto fail;
    p->i_log_level = X264_LOG_ERROR;
    p->i_width = width;
    p->i_height = height;
    p->i_csp = half_chroma ? X264_CSP_I420 : X264_CSP_I444;
    p->i_threads = threads;
    p->b_sliced_threads = threads > 1;
    p->i_slice_count = threads;
    p->i_keyint_max = X264_KEYINT_MAX_INFINITE;
    p->i_scenecut_threshold = 0;
    // Each picture brings its own quantizer. Rate control would blur the most changed ones, and
    // costs time. x264 clamps those quantizers to the ones it derives here for I, P and B
    // pictures: the largest ratios it takes spread them 20 steps to either side, from 15 to 51.
    p->rc.i_rc_method = X264_RC_CQP;
    p->rc.i_qp_constant = 35;
    p->rc.f_ip_factor = 10.0f;
    p->rc.f_pb_factor = 10.0f;
    // Text and edges need small blocks: these make a picture up to a third smaller, in about the
    // same time.
    p->analyse.inter = X264_ANALYSE_I4x4 | X264_ANALYSE_I8x8;
    // Packs tighter, but its time grows with the size of the picture on both sides.
    p->b_cabac = compact;
    p->vui.b_fullrange = 1;
    p->vui.i_colmatrix = 1;
    p->b_repeat_headers = 1;
    p->b_annexb = 1;
    // The caller keeps the reconstruction as the reference shared with the decoder.
    p->b_full_recon = 1;
    if (x264_param_apply_profile(p, half_chroma ? "high" : "high444") < 0) goto fail;
    e->x264 = x264_encoder_open(p);
    if (!e->x264) goto fail;
    return e;
fail:
    free(e);
    return NULL;
}

// For the pictures of a camera, or of a `screen`: 4:2:0, at an even quality below `kbps`.
struct shakkei_h264_enc *shakkei_stream_enc_open(int width, int height, int fps, int kbps,
                                                 int screen) {
    struct shakkei_h264_enc *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    x264_param_t *p = &e->param;
    // A screen has many times the pixels, and no noise that finer searches would find.
    if (x264_param_default_preset(p, screen ? "superfast" : "veryfast", "zerolatency") < 0)
        goto fail;
    p->i_log_level = X264_LOG_ERROR;
    p->i_width = width;
    p->i_height = height;
    p->i_csp = X264_CSP_I420;
    p->i_threads = screen ? 4 : 1;
    p->b_sliced_threads = screen;
    p->i_fps_num = fps;
    p->i_fps_den = 1;
    p->b_vfr_input = 0;
    // The stream is reliable, so a picture stands on its own only when asked for.
    p->i_keyint_max = X264_KEYINT_MAX_INFINITE;
    p->i_scenecut_threshold = 0;
    p->rc.i_rc_method = X264_RC_CRF;
    p->rc.f_rf_constant = 23;
    p->rc.i_vbv_max_bitrate = kbps;
    // A quarter of a second. A page of text on a screen takes more at once, and is then still.
    p->rc.i_vbv_buffer_size = screen ? kbps / 4 * 3 : kbps / 4;
    p->vui.b_fullrange = screen;
    p->vui.i_colmatrix = screen ? 1 : 6;
    p->b_repeat_headers = 1;
    p->b_annexb = 1;
    if (x264_param_apply_profile(p, "high") < 0) goto fail;
    e->x264 = x264_encoder_open(p);
    if (!e->x264) goto fail;
    return e;
fail:
    free(e);
    return NULL;
}

void shakkei_h264_enc_close(struct shakkei_h264_enc *e) {
    x264_encoder_close(e->x264);
    free(e);
}

// Returns the size of the bitstream, or a negative value. `out` and `recon` stay valid until the
// next call.
int shakkei_h264_enc_encode(struct shakkei_h264_enc *e, const uint8_t *yuv, int stride, int qp,
                          const uint8_t **out, struct planes *recon) {
    x264_picture_t in, pic;
    x264_picture_init(&in);
    in.i_type = X264_TYPE_AUTO;
    in.i_pts = e->pts++;
    in.i_qpplus1 = qp + 1;
    int half_chroma = e->param.i_csp == X264_CSP_I420;
    in.img.i_csp = e->param.i_csp;
    in.img.i_plane = 3;
    uint8_t *plane = (uint8_t *)yuv;
    for (int i = 0; i < 3; i++) {
        int half = i > 0 && half_chroma;
        in.img.plane[i] = plane;
        in.img.i_stride[i] = stride >> half;
        plane += (size_t)(stride >> half) * (e->param.i_height >> half);
    }
    x264_nal_t *nals;
    int count;
    int size = x264_encoder_encode(e->x264, &nals, &count, &in, &pic);
    if (size <= 0) return -1;
    *out = nals[0].p_payload;
    for (int i = 0; i < 3; i++) {
        recon->data[i] = pic.img.plane[i];
        recon->stride[i] = pic.img.i_stride[i];
    }
    recon->half_chroma = half_chroma;
    recon->chroma_step = 1;
    if (half_chroma) {
        // x264 keeps the two chroma planes interleaved.
        if (pic.img.i_csp != X264_CSP_NV12) return -2;
        recon->data[2] = pic.img.plane[1] + 1;
        recon->stride[2] = pic.img.i_stride[1];
        recon->chroma_step = 2;
    }
    return size;
}

// `yuv` is three planes without padding. As shakkei_h264_enc_encode otherwise.
int shakkei_stream_enc_encode(struct shakkei_h264_enc *e, const uint8_t *yuv, int key,
                              const uint8_t **out) {
    x264_picture_t in, pic;
    x264_picture_init(&in);
    in.i_type = key ? X264_TYPE_IDR : X264_TYPE_AUTO;
    in.i_pts = e->pts++;
    in.img.i_csp = X264_CSP_I420;
    in.img.i_plane = 3;
    size_t luma = (size_t)e->param.i_width * e->param.i_height;
    in.img.plane[0] = (uint8_t *)yuv;
    in.img.plane[1] = in.img.plane[0] + luma;
    in.img.plane[2] = in.img.plane[1] + luma / 4;
    in.img.i_stride[0] = e->param.i_width;
    in.img.i_stride[1] = in.img.i_stride[2] = e->param.i_width / 2;
    x264_nal_t *nals;
    int count;
    int size = x264_encoder_encode(e->x264, &nals, &count, &in, &pic);
    if (size <= 0) return -1;
    *out = nals[0].p_payload;
    return size;
}
#endif

struct shakkei_h264_dec {
    AVCodecContext *ctx;
    AVPacket *pkt;
    AVFrame *frame;
};

void shakkei_h264_dec_close(struct shakkei_h264_dec *d) {
    av_frame_free(&d->frame);
    av_packet_free(&d->pkt);
    avcodec_free_context(&d->ctx);
    free(d);
}

struct shakkei_h264_dec *shakkei_h264_dec_open(int threads, int jpeg) {
    const AVCodec *codec = avcodec_find_decoder_by_name(jpeg ? "mjpeg" : "h264");
    struct shakkei_h264_dec *d = calloc(1, sizeof(*d));
    if (!d) return NULL;
    d->ctx = codec ? avcodec_alloc_context3(codec) : NULL;
    d->pkt = av_packet_alloc();
    d->frame = av_frame_alloc();
    if (!d->ctx || !d->pkt || !d->frame) goto fail;
    d->ctx->flags |= AV_CODEC_FLAG_LOW_DELAY;
    d->ctx->thread_type = FF_THREAD_SLICE;
    d->ctx->thread_count = threads;
    d->ctx->err_recognition = AV_EF_EXPLODE;
    if (avcodec_open2(d->ctx, codec, NULL) < 0) goto fail;
    return d;
fail:
    shakkei_h264_dec_close(d);
    return NULL;
}

// Decodes one picture of exactly `width` x `height` into `d->frame`.
static int decode(struct shakkei_h264_dec *d, const uint8_t *data, int size, int width,
                  int height) {
    if (av_new_packet(d->pkt, size) < 0) return -1; // zeroes the padding
    memcpy(d->pkt->data, data, size);
    int ret = avcodec_send_packet(d->ctx, d->pkt);
    av_packet_unref(d->pkt);
    if (ret < 0) return -2;
    if (avcodec_receive_frame(d->ctx, d->frame) < 0) return -3;
    if (d->frame->width != width || d->frame->height != height) return -4;
    return 0;
}

// Decodes one picture of exactly `width` x `height`. Returns 0, or a negative value.
// `out` stays valid until the next call.
int shakkei_h264_dec_decode(struct shakkei_h264_dec *d, const uint8_t *data, int size, int width,
                          int height, struct planes *out) {
    int ret = decode(d, data, size, width, height);
    if (ret < 0) return ret;
    AVFrame *f = d->frame;
    out->half_chroma = f->format == AV_PIX_FMT_YUV420P || f->format == AV_PIX_FMT_YUVJ420P;
    if (!out->half_chroma && f->format != AV_PIX_FMT_YUV444P && f->format != AV_PIX_FMT_YUVJ444P)
        return -5;
    out->chroma_step = 1;
    for (int i = 0; i < 3; i++) {
        out->data[i] = f->data[i];
        out->stride[i] = f->linesize[i];
    }
    return 0;
}

struct camera_planes {
    const uint8_t *data[3];
    int stride[3];
    int half_columns; // of the chroma planes
    int half_rows;
    int full_range;
};

// As shakkei_h264_dec_decode, for the pictures of cameras.
int shakkei_camera_dec_decode(struct shakkei_h264_dec *d, const uint8_t *data, int size, int width,
                              int height, struct camera_planes *out) {
    int ret = decode(d, data, size, width, height);
    if (ret < 0) return ret;
    AVFrame *f = d->frame;
    switch (f->format) {
    case AV_PIX_FMT_YUV420P:
    case AV_PIX_FMT_YUVJ420P: out->half_columns = out->half_rows = 1; break;
    case AV_PIX_FMT_YUV422P:
    case AV_PIX_FMT_YUVJ422P: out->half_columns = 1; out->half_rows = 0; break;
    case AV_PIX_FMT_YUV444P:
    case AV_PIX_FMT_YUVJ444P: out->half_columns = out->half_rows = 0; break;
    default: return -5;
    }
    out->full_range = f->color_range == AVCOL_RANGE_JPEG;
    for (int i = 0; i < 3; i++) {
        out->data[i] = f->data[i];
        out->stride[i] = f->linesize[i];
    }
    return 0;
}
