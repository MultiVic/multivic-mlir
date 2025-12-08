#include "launch_kernel.h"
#include "command_interface.h"
#include "memcopy.h"

static CommandInterface *CMD_IFACE = (CommandInterface *)CMD_IFACE_ADDR_GLOBAL;

void launch_kernel(uint32_t kernel_id, void *args_ptr, size_t args_size)
{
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
