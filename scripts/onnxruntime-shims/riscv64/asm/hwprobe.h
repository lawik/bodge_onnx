/* Stand-in for <asm/hwprobe.h> on toolchains whose kernel headers predate
   Linux 6.4. glibc's <sys/hwprobe.h> carries its own copy of the interface. */
#ifndef BODGE_ONNX_ASM_HWPROBE_H
#define BODGE_ONNX_ASM_HWPROBE_H

#include <sys/hwprobe.h>

#ifndef __NR_riscv_hwprobe
#define __NR_riscv_hwprobe 258
#endif

#endif
