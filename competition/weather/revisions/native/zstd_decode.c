/* Decode independent stock Zstandard frames with a transmitted dictionary. */
#include <arpa/inet.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <zstd.h>

int main(int argc, char **argv) {
    if (argc != 2) {
        return 2;
    }
    FILE *file = fopen(argv[1], "rb");
    if (!file || fseek(file, 0, SEEK_END)) {
        return 3;
    }
    long length = ftell(file);
    if (length < 0 || length > 16000000 || fseek(file, 0, SEEK_SET)) {
        return 4;
    }
    char *dict = malloc((size_t)length + 1);
    if (!dict || fread(dict, 1, (size_t)length, file) != (size_t)length || fclose(file)) {
        return 5;
    }
    ZSTD_DDict *table = ZSTD_createDDict(dict, (size_t)length);
    ZSTD_DCtx *state = ZSTD_createDCtx();
    if (!table || !state) {
        return 6;
    }
    for (;;) {
        uint32_t prefix;
        size_t header = fread(&prefix, 1, 4, stdin);
        if (!header && feof(stdin)) {
            break;
        }
        if (header != 4) {
            return 7;
        }
        size_t bytes = ntohl(prefix);
        if (!bytes || bytes > 110000000) {
            return 8;
        }
        char *frame = malloc(bytes);
        if (!frame || fread(frame, 1, bytes, stdin) != bytes) {
            return 9;
        }
        unsigned long long raw = ZSTD_getFrameContentSize(frame, bytes);
        if (raw > 101000000 || ZSTD_findFrameCompressedSize(frame, bytes) != bytes) {
            return 10;
        }
        char *output = malloc((size_t)raw + 1);
        if (!output) {
            return 11;
        }
        size_t recovered = ZSTD_decompress_usingDDict(state, output, (size_t)raw, frame, bytes, table);
        if (ZSTD_isError(recovered) || recovered != raw) {
            return 12;
        }
        prefix = htonl((uint32_t)raw);
        if (fwrite(&prefix, 1, 4, stdout) != 4 || fwrite(output, 1, (size_t)raw, stdout) != raw) {
            return 13;
        }
        free(output);
        free(frame);
    }
    ZSTD_freeDCtx(state);
    ZSTD_freeDDict(table);
    free(dict);
    return fflush(stdout) ? 14 : 0;
}
