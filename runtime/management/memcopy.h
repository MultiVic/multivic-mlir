#pragma once

#include <stdint.h>

typedef struct
{
    int64_t rank;
    void *descriptor;
} UnrankedMemRefType;

void memrefCopy(int64_t elemSize, UnrankedMemRefType *src, UnrankedMemRefType *dst);
