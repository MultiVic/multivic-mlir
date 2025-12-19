#pragma once
#include <stddef.h>
#include <stdint.h>

void launch_kernel(uint32_t kernel_id, void *args_ptr, size_t args_size, uint16_t core_id);
void wait_for_kernel_completion(uint16_t core_id);
