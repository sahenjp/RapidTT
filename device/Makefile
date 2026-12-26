# Cross-compiles the Blackhole device code: the HAL's assembly and every kernel in device/kernels.
#
#   make -C device                the archive build/device/librapidtt_bh_device.a
#   make -C device RISC=3         kernels for one processor only (BH_RISC_*), in build/device/risc3
#   make -C device DEFS=-DBH_DST_ACCUM=1 BUILD=/some/dir     other options, in a directory of their own
#   make -C device check          the HAL headers compile, each on its own

ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
DEVICE := $(ROOT)/device
BUILD ?= $(ROOT)/build/device$(if $(RISC),/risc$(RISC))

CC := clang
AR := $(or $(shell command -v llvm-ar 2>/dev/null),ar)
# Without -mno-relax clang aligns functions with 2-byte nops, which only a relaxing linker takes out.
TARGET_FLAGS := --target=riscv32-unknown-none-elf -march=rv32im -mabi=ilp32 -mno-relax
CFLAGS := $(TARGET_FLAGS) -ffreestanding -O2 -std=c11 -Wall -Wextra -I$(DEVICE)/hal
CFLAGS += $(if $(RISC),-DBH_RISC=$(RISC)) $(DEFS)

KERNELS := $(wildcard $(DEVICE)/kernels/*.c)
HEADERS := $(wildcard $(DEVICE)/hal/*.h)
STARTUP := $(BUILD)/bh_crt0.o $(BUILD)/bh_boot.o $(BUILD)/bh_tensix_asm.o
OBJECTS := $(STARTUP) $(patsubst $(DEVICE)/kernels/%.c,$(BUILD)/%.o,$(KERNELS))
LIBRARY := $(BUILD)/librapidtt_bh_device.a

.PHONY: all check link-check clean
.DELETE_ON_ERROR:

all: $(LIBRARY)

# From scratch each time, so that objects of deleted kernels do not stay in it.
$(LIBRARY): $(OBJECTS)
	rm -f $@
	$(AR) rcs $@ $^

$(BUILD)/bh_crt0.o: $(DEVICE)/hal/bh_crt0.S $(DEVICE)/hal/bh_regs.h | $(BUILD)
	$(CC) $(TARGET_FLAGS) -I$(DEVICE)/hal $(if $(RISC),-DBH_RISC=$(RISC)) $(DEFS) -c -o $@ $<

$(BUILD)/bh_boot.o: $(DEVICE)/hal/bh_boot.c $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) -Werror -MMD -MP -c -o $@ $<

$(BUILD)/bh_tensix_asm.o: $(DEVICE)/hal/bh_tensix_asm.S $(HEADERS) | $(BUILD)
	$(CC) $(TARGET_FLAGS) -I$(DEVICE)/hal -c -o $@ $<

$(BUILD)/%.o: $(DEVICE)/kernels/%.c | $(BUILD)
	$(CC) $(CFLAGS) -MMD -MP -c -o $@ $<

$(BUILD):
	mkdir -p $@

check:
	set -e; for h in $(HEADERS); do $(CC) $(CFLAGS) -Werror -fsyntax-only -x c -include $$h /dev/null; done

$(BUILD)/link-check.o: $(DEVICE)/Makefile | $(BUILD)
	printf '%s\n' 'volatile unsigned probe;' 'void kernel_main(void) { probe++; }' | \
	    $(CC) $(CFLAGS) -Werror -x c -c -o $@ -

link-check: $(STARTUP) $(BUILD)/link-check.o
	ld.lld --fatal-warnings -T $(DEVICE)/hal/bh_l1.ld -o $(BUILD)/link-check.elf $^
	llvm-objdump -f $(BUILD)/link-check.elf | grep -F 'file format elf32-littleriscv'
	llvm-readelf -h $(BUILD)/link-check.elf | grep -E 'Type: +EXEC'
	llvm-readelf -h $(BUILD)/link-check.elf | grep -E 'Entry point address: +0x1000$$'

clean:
	rm -f $(OBJECTS) $(OBJECTS:.o=.d) $(LIBRARY) $(BUILD)/link-check.o $(BUILD)/link-check.elf

-include $(OBJECTS:.o=.d)
