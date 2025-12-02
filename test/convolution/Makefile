# Makefile
MLIR_OBJ_FILE ?= output.o

# Compiler and flags
CC = clang
INCLUDE_DIRS = -I../../runtime/
CFLAGS = -Wall -g -O0 $(INCLUDE_DIRS)
LDFLAGS = ../../build/llvm-project/lib/libmlir_c_runner_utils.so

# Target executable name
TARGET = test-program.elf

# List of all object files
# Assumes mvm_compile has already produced output.o
RUNTIME_OBJ = mvm_runtime.o

OBJS = main.o $(MLIR_OBJ_FILE) $(RUNTIME_OBJ)

# The default rule: build the executable
all: $(TARGET)

# Rule to link the final executable
$(TARGET): $(OBJS)
	$(CC) $(LDFLAGS) -o $(TARGET) $(OBJS)
	@echo "---"
	@echo "Successfully linked executable: $(TARGET)"
	@echo "Run with: ./$(TARGET)"
	@echo "---"

# Rule to compile the runtime
mvm_runtime.o: ../../runtime/mvm_runtime.c ../../runtime/mvm_runtime.h
	$(CC) $(CFLAGS) -c ../../runtime/mvm_runtime.c -o mvm_runtime.o

# Rule to compile the C driver
main.o: main.c
	$(CC) $(CFLAGS) -c main.c -o main.o

# Rule for cleaning up build files
clean:
	rm -f $(TARGET) $(OBJS)

.PHONY: all clean
