#include "command_interface.h"
#include "profiling.h"

#define PROFILING_ENABLED

// --- Interface to Generated Code ---
// The compiler/user must define these in the application code
typedef void (*KernelFunc)(void *args);

extern const KernelFunc kernel_table[];
extern const uint32_t kernel_table_size;

static CommandInterface *CMD_IFACE = (CommandInterface *)CMD_IFACE_ADDR_LOCAL;

// --- Worker Main Loop ---
void worker_main()
{
    // Reset status to IDLE so MC knows we are alive and ready
    // TODO Maybe the memory is already zeroed on startup.Could happen that the management core writes commands before
    // we set this. This would make the worker miss the first command.
    CMD_IFACE->status = CMD_IDLE;

    while (1)
    {
        // Wait for Work
        while (CMD_IFACE->status != CMD_READY)
        {
            // Optional: __asm__ volatile("wfi");
        }

        CMD_IFACE->status = CMD_RUNNING;

        uint32_t id = CMD_IFACE->kernel_id;

        if (id < kernel_table_size)
        {
            KernelFunc kernel = kernel_table[id];
            // Pass the address of the argument buffer
            kernel((void *)CMD_IFACE->args_buffer);
        }
        else
        {
            // Error handling: Invalid ID
            // In debug mode, we could write an error code back
        }

#ifdef PROFILING_ENABLED
        writeStamp(0x01, 0xFF); // Profiling: Finished kernel, second argument is unused here
#endif

        // 6. Signal Completion
        // Setting IDLE immediately allows the next command to be queued.
        // No return value is allowed. We use a buffer in SPM as out argument and copy back anyway.
        CMD_IFACE->status = CMD_IDLE;
    }
}
