// C11 startup bridge exposing header-local HAL init routines to bh_crt0.S.
#include "bh_compute.h"

void bh_boot_init(uint32_t risc) {
    bh_configure_csr();
    if (risc == BH_RISC_BRISC) {
        bh_core_boot();
    }
}
