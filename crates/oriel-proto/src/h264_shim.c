// Low-latency H.264 4:4:4 (full range, BT.709): x264 to encode, libavcodec to decode.
// One picture in, one picture out: no lookahead, no frame threads, no B-frames.
#include <libavcodec/avcodec.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct planes {
    const uint8_t *data[3];
    int stride[3];
};

#ifdef ORIEL_H264_ENCODER
#include <x264.h>

struct oriel_h264_enc {
    x264_t *x264;
    x264_param_t param;
    int64_t pts;
};

struct oriel_h264_enc *oriel_h264_enc_open(int width, int height, int threads, int compact) {
    struct oriel_h264_enc *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    x264_param_t *p = &e->param;
    if (x264_param_default_preset(p, "ultrafast", "zerolatency") < 0) goto fail;
    p->i_log_level = X264_LOG_ERROR;
    p->i_width = width;
    p->i_height = height;
    p->i_csp = X264_CSP_I444;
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
    if (x264_param_apply_profile(p, "high444") < 0) goto fail;
    e->x264 = x264_encoder_open(p);
    if (!e->x264) goto fail;
    return e;
fail:
    free(e);
    return NULL;
}

void oriel_h264_enc_close(struct oriel_h264_enc *e) {
    x264_encoder_close(e->x264);
    free(e);
}

// Returns the size of the bitstream, or a negative value. `out` and `recon` stay valid until the
// next call.
int oriel_h264_enc_encode(struct oriel_h264_enc *e, const uint8_t *yuv, int stride, int qp,
                          const uint8_t **out, struct planes *recon) {
    x264_picture_t in, pic;
    x264_picture_init(&in);
    in.i_type = X264_TYPE_AUTO;
    in.i_pts = e->pts++;
    in.i_qpplus1 = qp + 1;
    in.img.i_csp = X264_CSP_I444;
    in.img.i_plane = 3;
    for (int i = 0; i < 3; i++) {
        in.img.plane[i] = (uint8_t *)yuv + (size_t)stride * e->param.i_height * i;
        in.img.i_stride[i] = stride;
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
    return size;
}
#endif

struct oriel_h264_dec {
    AVCodecContext *ctx;
    AVPacket *pkt;
    AVFrame *frame;
};

void oriel_h264_dec_close(struct oriel_h264_dec *d) {
    av_frame_free(&d->frame);
    av_packet_free(&d->pkt);
    avcodec_free_context(&d->ctx);
    free(d);
}

struct oriel_h264_dec *oriel_h264_dec_open(int threads) {
    const AVCodec *codec = avcodec_find_decoder_by_name("h264");
    struct oriel_h264_dec *d = calloc(1, sizeof(*d));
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
    oriel_h264_dec_close(d);
    return NULL;
}

// Decodes one picture of exactly `width` x `height`. Returns 0, or a negative value.
// `out` stays valid until the next call.
int oriel_h264_dec_decode(struct oriel_h264_dec *d, const uint8_t *data, int size, int width,
                          int height, struct planes *out) {
    if (av_new_packet(d->pkt, size) < 0) return -1; // zeroes the padding
    memcpy(d->pkt->data, data, size);
    int ret = avcodec_send_packet(d->ctx, d->pkt);
    av_packet_unref(d->pkt);
    if (ret < 0) return -2;
    if (avcodec_receive_frame(d->ctx, d->frame) < 0) return -3;
    AVFrame *f = d->frame;
    if (f->width != width || f->height != height) return -4;
    if (f->format != AV_PIX_FMT_YUV444P && f->format != AV_PIX_FMT_YUVJ444P) return -5;
    for (int i = 0; i < 3; i++) {
        if (f->linesize[i] < width) return -6;
        out->data[i] = f->data[i];
        out->stride[i] = f->linesize[i];
    }
    return 0;
}
