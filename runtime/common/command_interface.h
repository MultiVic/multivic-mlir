#pragma once

#include <stddef.h>
#include <stdint.h>

// --- Configuration ---
// Must match the .cmd_interface section in worker/linker.ld
// TODO Define symbol in linker script
#define CMD_IFACE_ADDR 0x20010000

// --- Status Codes ---
typedef enum
{
    CMD_IDLE = 0,    // Worker is waiting
    CMD_READY = 1,   // Management has written data, Worker should run
    CMD_RUNNING = 2, // Worker is executing
    CMD_DONE = 3     // Worker finished (optional sync state)
} CmdStatus;

// --- Mailbox Structure ---
// 128 Bytes total size
// TODO Make the args_buffer size dependent on total size defined in linker script
typedef struct
{
    volatile uint32_t status; // 0x00
    uint32_t kernel_id;       // 0x04
    uint64_t reserved;        // 0x08 (Padding/Alignment)
    uint8_t args_buffer[112]; // 0x10 (Generic buffer for arguments)
} CommandInterface;

// Helper macro to access the hardware location
#define CMD_IFACE ((CommandInterface *)CMD_IFACE_ADDR)
