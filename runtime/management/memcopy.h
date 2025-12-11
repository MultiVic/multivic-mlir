#pragma once

#include <stddef.h>
#include <stdint.h>

typedef struct
{
    int64_t rank;
    void *descriptor;
} UnrankedMemRefType;

void *memcpy(void *dest, const void *src, size_t n);
void *memset(void *dest, int c, size_t n);

void memrefCopy(int64_t elemSize, UnrankedMemRefType *src, UnrankedMemRefType *dst);
