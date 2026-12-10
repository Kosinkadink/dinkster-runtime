/* External VRAM pressure: fills the visible Intel GPU until only TARGET_MIB stays free,
 * prints "ready", holds the memory until stdin closes, then frees it and exits. */
#include <level_zero/ze_api.h>
#include <level_zero/zes_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t free_bytes(zes_mem_handle_t m) {
    zes_mem_state_t st = {ZES_STRUCTURE_TYPE_MEM_STATE};
    zesMemoryGetState(m, &st);
    return (size_t)st.free;
}

int main(int argc, char** argv) {
    size_t target = (size_t)(argc > 1 ? atol(argv[1]) : 64) << 20;
    if (zeInit(ZE_INIT_FLAG_GPU_ONLY) || zesInit(0)) return 2;
    uint32_t n = 1; ze_driver_handle_t drv; zeDriverGet(&n, &drv);
    n = 1; ze_device_handle_t dev; zeDeviceGet(drv, &n, &dev);
    n = 1; zes_driver_handle_t sdrv; zesDriverGet(&n, &sdrv);
    n = 1; zes_device_handle_t sdev; zesDeviceGet(sdrv, &n, &sdev);
    n = 1; zes_mem_handle_t mem; zesDeviceEnumMemoryModules(sdev, &n, &mem);
    ze_context_desc_t cd = {ZE_STRUCTURE_TYPE_CONTEXT_DESC};
    ze_context_handle_t ctx; zeContextCreate(drv, &cd, &ctx);
    ze_command_queue_desc_t qd = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, NULL, 0, 0, 0, ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS, 0};
    ze_command_list_handle_t imm; zeCommandListCreateImmediate(ctx, dev, &qd, &imm);
    void* ptrs[256]; int np = 0; size_t total = 0;
    while (np < 256) {
        size_t f = free_bytes(mem);
        if (f <= target + (16 << 20)) break;
        size_t take = f - target; if (take > (1ull << 30)) take = 1ull << 30;
        ze_device_mem_alloc_desc_t dd = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
        void* p = NULL;
        if (zeMemAllocDevice(ctx, &dd, take, 0, dev, &p) || !p) break;
        unsigned char pat = 0x77;
        zeCommandListAppendMemoryFill(imm, p, &pat, 1, take, NULL, 0, NULL);
        zeCommandListHostSynchronize(imm, UINT64_MAX);
        ptrs[np++] = p; total += take;
    }
    printf("ready held=%zu free=%zu\n", total, free_bytes(mem));
    fflush(stdout);
    char buf[64];
    while (fgets(buf, sizeof buf, stdin)) {}
    for (int i = 0; i < np; i++) zeMemFree(ctx, ptrs[i]);
    printf("released free=%zu\n", free_bytes(mem));
    return 0;
}
