#include "launch_kernel.h"
#include "command_interface.h"
#include "memcopy.h"

#ifndef CMD_IFACE_ADDR_GLOBAL
#error "CMD_IFACE_ADDR_GLOBAL not defined! Check Makefile."
#endif

#ifndef CMD_IFACE_OFFSET
#error "CMD_IFACE_OFFSET not defined! Check Makefile."
#endif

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

    // TODO Blocking until kernel done, we want to remove this later when executing on multiple workers
    while (CMD_IFACE->status != CMD_IDLE)
    {
        // Wait for worker to finish and reset to IDLE
    }
}
