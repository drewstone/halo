/* Decode exactly one complete, checksummed native Zstandard frame using libzstd. */
#include <stdio.h>
#include <stdlib.h>
#include <zstd.h>

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    FILE *src = fopen(argv[1], "rb");
    if (!src || fseek(src, 0, SEEK_END) != 0) return 3;
    long length = ftell(src);
    if (length <= 0 || fseek(src, 0, SEEK_SET) != 0) return 4;
    size_t size = (size_t)length;
    void *wire = malloc(size);
    if (!wire || fread(wire, 1, size, src) != size || fclose(src) != 0) return 5;
    if (ZSTD_findFrameCompressedSize(wire, size) != size) return 6;
    unsigned long long raw_bytes = ZSTD_getFrameContentSize(wire, size);
    if (raw_bytes == ZSTD_CONTENTSIZE_ERROR || raw_bytes == ZSTD_CONTENTSIZE_UNKNOWN || raw_bytes > 101000000) return 7;
    void *raw = malloc(raw_bytes ? (size_t)raw_bytes : 1);
    if (!raw) return 8;
    size_t decoded = ZSTD_decompress(raw, (size_t)raw_bytes, wire, size);
    if (ZSTD_isError(decoded) || decoded != raw_bytes) return 9;
    FILE *dest = fopen(argv[2], "wb");
    if (!dest || fwrite(raw, 1, decoded, dest) != decoded || fclose(dest) != 0) return 10;
    free(raw);
    free(wire);
    return 0;
}
