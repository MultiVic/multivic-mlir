#include "launch_kernel.h"
#include "command_interface.h"
#include "memcopy.h"
#include "profiling.h"

#ifndef CMD_IFACE_ADDR_GLOBAL
#error "CMD_IFACE_ADDR_GLOBAL not defined! Check Makefile."
#endif

#ifndef CMD_IFACE_OFFSET
#error "CMD_IFACE_OFFSET not defined! Check Makefile."
#endif

#define PROFILING_ENABLED

void launch_kernel(uint32_t kernel_id, void *args_ptr, size_t args_size, uint16_t core_id)
{
    CommandInterface *CMD_IFACE =
        (CommandInterface *)((uint32_t)CMD_IFACE_ADDR_GLOBAL + core_id * (uint32_t)CMD_IFACE_OFFSET);

    if (args_size > sizeof(CMD_IFACE->args_buffer))
    {
        // Error: Arguments too large for mailbox
        // In bare metal, we might trap or return error if signature allowed
        return;
    }

    // 2. Wait for Worker to be IDLE (Flow Control)
    // TODO if the compiler inserts checks beforehand, we can skip this wait here
    while (CMD_IFACE->status != CMD_IDLE)
    {
        // Busy wait
    }

    // Populate Mailbox
    // Copy arguments into the shared memory buffer
    memcpy((void *)CMD_IFACE->args_buffer, args_ptr, args_size);

    // Set the ID
    CMD_IFACE->kernel_id = kernel_id;

    CMD_IFACE->status = CMD_READY;

#ifdef PROFILING_ENABLED
    writeStamp(0x00, core_id); // Profiling: Stamp kernel launch with core ID
#endif
}

void wait_for_kernel_completion(uint16_t core_id)
{
#ifdef PROFILING_ENABLED
    writeStamp(0x04, core_id); // Profiling: Reached wait and waiting for core with ID
#endif

    CommandInterface *CMD_IFACE =
        (CommandInterface *)((uint32_t)CMD_IFACE_ADDR_GLOBAL + core_id * (uint32_t)CMD_IFACE_OFFSET);

    // Wait for Worker to signal completion
    while (CMD_IFACE->status != CMD_IDLE)
    {
        // Busy wait
    }
}
