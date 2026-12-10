/* Integer-only deterministic reference for TinyQwen3 1.8M, context 255. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { HIDDEN = 256, FFN = 768, HEAD_DIM = 64, VOCAB = 1024, WINDOW = 255, UNIT = 1024, EXP_LIMIT = 16384 };
typedef struct {
    int n, m;
    int32_t *scale;
    int8_t *weight;
} Matrix;
typedef struct {
    int16_t input_norm[HIDDEN], post_attention_norm[HIDDEN], query_norm[HEAD_DIM], key_norm[HEAD_DIM];
    Matrix q, k, v, o, gate, up, down;
    int16_t keys[WINDOW][128], values[WINDOW][128];
} Layer;
static Layer layer[2];
static Matrix embedding;
static int16_t final_norm[HIDDEN], cos_table[WINDOW][32], sin_table[WINDOW][32];
static uint32_t exp_table[EXP_LIMIT + 1];
static int active;

static int read_array(FILE *f, void *p, size_t s, size_t n) {
    return fread(p, s, n, f) == n;
}
static int read_matrix(FILE *f, Matrix *a, int n, int m) {
    a->n = n;
    a->m = m;
    a->scale = malloc((size_t)n * sizeof(int32_t));
    a->weight = malloc((size_t)n * m);
    return a->scale && a->weight && read_array(f, a->scale, 4, n) &&
           read_array(f, a->weight, 1, (size_t)n * m);
}
static void release_matrix(Matrix *matrix) {
    free(matrix->scale);
    free(matrix->weight);
    memset(matrix, 0, sizeof(*matrix));
}

void close_qwen(void) {
    release_matrix(&embedding);
    for (int i = 0; i < 2; i++) {
        Layer *z = &layer[i];
        Matrix *matrices[] = {&z->q, &z->k, &z->v, &z->o, &z->gate, &z->up, &z->down};
        for (unsigned j = 0; j < sizeof(matrices) / sizeof(matrices[0]); j++)
            release_matrix(matrices[j]);
    }
    active = 0;
}

int open_qwen(const char *file) {
    uint16_t endian = 1;
    if (*(uint8_t *)&endian != 1 || active)
        return -1;
    FILE *f = fopen(file, "rb");
    if (!f)
        return -2;
    char tag[4];
    int ok = read_array(f, tag, 1, 4) && !memcmp(tag, "QWQ1", 4) && read_matrix(f, &embedding, VOCAB, HIDDEN);
    for (int j = 0; j < 2 && ok; j++) {
        Layer *p = &layer[j];
        ok = read_array(f, p->input_norm, 2, HIDDEN) && read_array(f, p->post_attention_norm, 2, HIDDEN) &&
             read_array(f, p->query_norm, 2, HEAD_DIM) && read_array(f, p->key_norm, 2, HEAD_DIM) &&
             read_matrix(f, &p->q, HIDDEN, HIDDEN) && read_matrix(f, &p->k, 128, HIDDEN) &&
             read_matrix(f, &p->v, 128, HIDDEN) && read_matrix(f, &p->o, HIDDEN, HIDDEN) &&
             read_matrix(f, &p->gate, FFN, HIDDEN) && read_matrix(f, &p->up, FFN, HIDDEN) &&
             read_matrix(f, &p->down, HIDDEN, FFN);
    }
    ok = ok && read_array(f, final_norm, 2, HIDDEN) && read_array(f, cos_table, 2, WINDOW * 32) &&
         read_array(f, sin_table, 2, WINDOW * 32) && read_array(f, exp_table, 4, EXP_LIMIT + 1) &&
         fgetc(f) == EOF;
    fclose(f);
    if (!ok) {
        close_qwen();
        return -3;
    }
    active = 1;
    return 0;
}
/* Symmetric rounding makes the signed fixed-point operations independent of the compiler. */
static int32_t ratio(int64_t num, int64_t den) {
    return num >= 0 ? (int32_t)((num + den / 2) / den) : -(int32_t)((-num + den / 2) / den);
}
static int16_t clip(int32_t x) {
    return x > 32767 ? 32767 : x < -32768 ? -32768 : (int16_t)x;
}
static uint32_t isqrt64(uint64_t n) {
    uint64_t r = 0, b = 1ULL << 62;
    while (b > n)
        b >>= 2;
    while (b) {
        if (n >= r + b) {
            n -= r + b;
            r = (r >> 1) + b;
        } else
            r >>= 1;
        b >>= 2;
    }
    return (uint32_t)r;
}
/* The integer root retains eight extra fractional bits for RMS normalization. */
static void norm(const int16_t *x, const int16_t *g, int n, int16_t *y) {
    uint64_t sum = 0;
    for (int j = 0; j < n; j++)
        sum += (uint64_t)((int64_t)x[j] * x[j]);
    uint32_t den = isqrt64(((sum + (uint64_t)n) << 16) / n);
    for (int j = 0; j < n; j++)
        y[j] = clip(ratio((int64_t)x[j] * g[j] * 256, den));
}
/* The exporter proves that each int8 row times a full-range int16 activation fits in int32. */
static void linear(const Matrix *a, const int16_t *x, int16_t *y) {
    for (int r = 0; r < a->n; r++) {
        const int8_t *w = a->weight + (size_t)r * a->m;
        int32_t s = 0;
        for (int j = 0; j < a->m; j++)
            s += (int32_t)x[j] * (int32_t)w[j];
        y[r] = clip(ratio((int64_t)s * a->scale[r], 1 << 20));
    }
}
static int32_t exp_negative(int32_t difference) {
    return exp_table[difference >= EXP_LIMIT ? EXP_LIMIT : difference];
}
static int16_t silu(int16_t x) {
    int32_t a = x < 0 ? -(int32_t)x : x;
    int64_t e = exp_negative(a), u = 1 << 23;
    return clip(ratio((int64_t)x * (x >= 0 ? u : e), u + e));
}
static void rope(int16_t *x, int p) {
    for (int j = 0; j < 32; j++) {
        int32_t a = x[j], b = x[32 + j], c = cos_table[p][j], s = sin_table[p][j];
        x[j] = clip(ratio((int64_t)a * c - (int64_t)b * s, 32768));
        x[32 + j] = clip(ratio((int64_t)b * c + (int64_t)a * s, 32768));
    }
}
static void attend(Layer *z, int p, int16_t *q, int16_t *out) {
    int32_t scores[WINDOW];
    uint32_t ws[WINDOW];
    for (int h = 0; h < 4; h++) {
        int kv = (h / 2) * HEAD_DIM;
        const int16_t *query = q + h * HEAD_DIM;
        int32_t maxscore = INT32_MIN;
        for (int t = 0; t <= p; t++) {
            const int16_t *k = z->keys[t] + kv;
            int64_t sum = 0;
            for (int j = 0; j < HEAD_DIM; j++)
                sum += (int64_t)query[j] * k[j];
            scores[t] = ratio(sum, 8 * UNIT);
            if (scores[t] > maxscore)
                maxscore = scores[t];
        }
        int64_t den = 0;
        for (int t = 0; t <= p; t++) {
            ws[t] = exp_negative(maxscore - scores[t]);
            den += ws[t];
        }
        int64_t total[HEAD_DIM] = {0};
        for (int t = 0; t <= p; t++) {
            const int16_t *v = z->values[t] + kv;
            for (int j = 0; j < HEAD_DIM; j++)
                total[j] += (int64_t)ws[t] * v[j];
        }
        for (int j = 0; j < HEAD_DIM; j++)
            out[h * HEAD_DIM + j] = clip(ratio(total[j], den));
    }
}
int qwen_cdf(int token, int pos, uint32_t *cdf) {
    if (!active || token < 0 || token >= VOCAB || pos < 0 || pos >= WINDOW || !cdf)
        return -1;
    int16_t x[HIDDEN], a[HIDDEN], q[HIDDEN], k[128], v[128], att[HIDDEN], output[HIDDEN], gate[FFN], up[FFN],
        logits[VOCAB];
    const int8_t *row = embedding.weight + (size_t)token * HIDDEN;
    for (int j = 0; j < HIDDEN; j++)
        x[j] = clip(ratio((int64_t)row[j] * embedding.scale[token] * UNIT, 1 << 20));
    for (int b = 0; b < 2; b++) {
        Layer *z = &layer[b];
        norm(x, z->input_norm, HIDDEN, a);
        linear(&z->q, a, q);
        linear(&z->k, a, k);
        linear(&z->v, a, v);
        for (int h = 0; h < 4; h++) {
            norm(q + h * HEAD_DIM, z->query_norm, HEAD_DIM, q + h * HEAD_DIM);
            rope(q + h * HEAD_DIM, pos);
        }
        for (int h = 0; h < 2; h++) {
            norm(k + h * HEAD_DIM, z->key_norm, HEAD_DIM, k + h * HEAD_DIM);
            rope(k + h * HEAD_DIM, pos);
        }
        memcpy(z->keys[pos], k, sizeof(k));
        memcpy(z->values[pos], v, sizeof(v));
        attend(z, pos, q, att);
        linear(&z->o, att, output);
        for (int j = 0; j < HIDDEN; j++)
            x[j] = clip((int32_t)x[j] + output[j]);
        norm(x, z->post_attention_norm, HIDDEN, a);
        linear(&z->gate, a, gate);
        linear(&z->up, a, up);
        for (int j = 0; j < FFN; j++)
            gate[j] = clip(ratio((int64_t)silu(gate[j]) * up[j], UNIT));
        linear(&z->down, gate, output);
        for (int j = 0; j < HIDDEN; j++)
            x[j] = clip((int32_t)x[j] + output[j]);
    }
    norm(x, final_norm, HIDDEN, a);
    linear(&embedding, a, logits);
    int best = 0;
    for (int i = 1; i < VOCAB; i++)
        if (logits[i] > logits[best])
            best = i;
    uint32_t weights[VOCAB];
    uint64_t total = 0;
    for (int i = 0; i < VOCAB; i++) {
        weights[i] = exp_negative((int32_t)logits[best] - logits[i]);
        total += weights[i];
    }
    uint32_t assigned = 0;
    for (int i = 0; i < VOCAB; i++) {
        weights[i] = (uint32_t)(((uint64_t)weights[i] * (65536 - VOCAB)) / total) + 1;
        assigned += weights[i];
    }
    weights[best] += 65536 - assigned;
    cdf[0] = 0;
    for (int i = 0; i < VOCAB; i++)
        cdf[i + 1] = cdf[i] + weights[i];
    return cdf[VOCAB] == 65536 ? 0 : -2;
}
