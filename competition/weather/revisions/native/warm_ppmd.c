/* One independent PPMd7 model per length-delimited message. The immutable
   parent prime is reused by fork with copy-on-write. Encoding the public
   training prefix on both sides reconstructs the model. */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include "Ppmd7.h"

enum { MAX_MESSAGE = 101000000, MEMORY = 128 << 20 };
typedef struct {
    IByteOut vt;
    FILE *file;
} Sink;
typedef struct {
    IByteIn vt;
    const unsigned char *p, *end;
    int eof;
} Source;
static void *allocate(ISzAllocPtr a, size_t n) {
    (void)a;
    return malloc(n);
}
static void release(ISzAllocPtr a, void *p) {
    (void)a;
    free(p);
}
static void emit(IByteOutPtr obj, Byte b) {
    Sink *s = (Sink *)obj;
    if (s->file && fputc(b, s->file) == EOF) {
        _exit(10);
    }
}
static Byte take(IByteInPtr obj) {
    Source *src = (Source *)obj;
    if (src->p == src->end) {
        src->eof = 1;
        return 0;
    }
    return *src->p++;
}
static uint32_t crc32_bytes(const Byte *buf, size_t len) {
    uint32_t crc = 0xffffffff;
    for (size_t i = 0; i < len; i++) {
        crc ^= buf[i];
        for (int j = 0; j < 8; j++) {
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1)));
        }
    }
    return ~crc;
}
static int put_u32(FILE *f, uint32_t n) {
    n = htonl(n);
    return fwrite(&n, 4, 1, f) == 1;
}
static int encode(CPpmd7 *model, Byte *b, size_t n) {
    char *frame = NULL;
    size_t size = 0;
    FILE *target = open_memstream(&frame, &size);
    if (!target || !put_u32(target, n) || !put_u32(target, crc32_bytes(b, n))) {
        return 10;
    }
    Sink stream = {{emit}, target};
    model->rc.enc.Stream = &stream.vt;
    Ppmd7z_Init_RangeEnc(model);
    Ppmd7z_EncodeSymbols(model, b, b + n);
    Ppmd7z_Flush_RangeEnc(model);
    if (fclose(target) || !put_u32(stdout, size) || fwrite(frame, 1, size, stdout) != size) {
        return 11;
    }
    free(frame);
    return fflush(stdout) ? 12 : 0;
}
static int decode(CPpmd7 *model, Byte *b, size_t n) {
    if (n < 13) {
        return 13;
    }
    uint32_t raw, crc;
    memcpy(&raw, b, 4);
    raw = ntohl(raw);
    memcpy(&crc, b + 4, 4);
    crc = ntohl(crc);
    if (raw > MAX_MESSAGE) {
        return 14;
    }
    Byte *out = malloc(raw ? raw : 1);
    if (!out) {
        return 15;
    }
    Source stream = {{take}, b + 8, b + n, 0};
    model->rc.dec.Stream = &stream.vt;
    if (!Ppmd7z_RangeDec_Init(&model->rc.dec)) {
        return 16;
    }
    for (uint32_t i = 0; i < raw; i++) {
        int symbol = Ppmd7z_DecodeSymbol(model);
        if (symbol < 0 || stream.eof) {
            return 17;
        }
        out[i] = (Byte)symbol;
    }
    if (stream.eof || stream.p != stream.end || !Ppmd7z_RangeDec_IsFinishedOK(&model->rc.dec) ||
        crc != crc32_bytes(out, raw)) {
        return 18;
    }
    if (!put_u32(stdout, raw) || fwrite(out, 1, raw, stdout) != raw) {
        return 19;
    }
    free(out);
    return fflush(stdout) ? 20 : 0;
}
int main(int argc, char **argv) {
    if (argc != 4 || (strcmp(argv[1], "encode") && strcmp(argv[1], "decode"))) {
        fputs("warm_ppmd encode|decode ORDER SHARED_PREFIX <framed-in >framed-out\n", stderr);
        return 2;
    }
    int order = atoi(argv[2]);
    if (order < 2 || order > 64) {
        return 3;
    }
    int enc = !strcmp(argv[1], "encode");
    ISzAlloc alloc = {allocate, release};
    CPpmd7 model;
    Ppmd7_Construct(&model);
    if (!Ppmd7_Alloc(&model, MEMORY, &alloc)) {
        return 4;
    }
    Ppmd7_Init(&model, order);
    FILE *prefix = fopen(argv[3], "rb");
    if (!prefix) {
        return 5;
    }
    Sink discard = {{emit}, NULL};
    model.rc.enc.Stream = &discard.vt;
    Ppmd7z_Init_RangeEnc(&model);
    Byte buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), prefix)) > 0) {
        Ppmd7z_EncodeSymbols(&model, buf, buf + n);
    }
    if (ferror(prefix) || fclose(prefix)) {
        return 6;
    }
    for (;;) {
        uint32_t sz;
        n = fread(&sz, 1, 4, stdin);
        if (!n && feof(stdin)) {
            break;
        }
        if (n != 4 || (sz = ntohl(sz)) > MAX_MESSAGE) {
            return 7;
        }
        Byte *b = malloc(sz ? sz : 1);
        if (!b || fread(b, 1, sz, stdin) != sz) {
            return 8;
        }
        /* Child owns no mutable parent PPM state. Avoid stdio's exit-time
           rewind of an inherited input descriptor by using _exit(). */
        pid_t pid = fork();
        if (!pid) {
            _exit(enc ? encode(&model, b, sz) : decode(&model, b, sz));
        }
        int status;
        if (pid < 0 || waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status)) {
            fprintf(stderr, "message failed, child status %d\n", pid < 0 ? -1 : status);
            return 9;
        }
        free(b);
    }
    Ppmd7_Free(&model, &alloc);
    return 0;
}
