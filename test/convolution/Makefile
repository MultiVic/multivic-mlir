# Makefile
MLIR_OBJ_FILE ?= output.o

# Compiler and flags
CC = clang
CFLAGS = -Wall -g -O0
LDFLAGS = ../../build/llvm-project/lib/libmlir_c_runner_utils.so
LDFLAGS += -Wl,-T,weights.ld

# Target executable name
TARGET = test-program.elf

# List of all object files
# Assumes mvm_compile has already produced output.o
WEIGHTS_BIN = conv_op_weights.bin
WEIGHTS_OBJ = conv_op_weights.o

OBJS = main.o $(MLIR_OBJ_FILE) $(WEIGHTS_OBJ)

# The default rule: build the executable
all: $(TARGET)

$(WEIGHTS_OBJ): $(WEIGHTS_BIN)
	llvm-objcopy-19 \
        --input-target=binary \
        --output-target=elf64-x86-64 \
        --binary-architecture=x86_64 \
        --rename-section .data=.weights,alloc,load,readonly,data,contents \
        $< $@

# Rule to link the final executable
$(TARGET): $(OBJS)
	$(CC) $(LDFLAGS) -o $(TARGET) $(OBJS)
	@echo "---"
	@echo "Successfully linked executable: $(TARGET)"
	@echo "Run with: ./$(TARGET)"
	@echo "---"

# Rule to compile the C driver
main.o: main.c
	$(CC) $(CFLAGS) -c main.c -o main.o

# Rule for cleaning up build files
clean:
	rm -f $(TARGET) $(OBJS)

.PHONY: all clean
