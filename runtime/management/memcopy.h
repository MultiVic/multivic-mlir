#pragma once

#include <stddef.h>
#include <stdint.h>

typedef struct
{
    int32_t rank;
    void *descriptor;
} UnrankedMemRefType;

void *memcpy(void *dest, const void *src, size_t n);
void *memset(void *dest, int c, size_t n);

// Matches management-core call signature (IR uses i32 elemSize)
void memrefCopy(int32_t elemSize, UnrankedMemRefType *src, UnrankedMemRefType *dst);
