# Host OS Setup & Production Tuning for Intel Gaudi 2

This guide covers Linux host kernel parameters, device access, clean teardown discipline, and OS
sysctl/storage/network settings for running Gaudium reliably on Intel Gaudi 2 (HL-225).

Verify your host at any time without opening the card:

```bash
gaudium --doctor                    # full check, with the links between cards
gaudium --no-comm-layer --doctor    # one card: leave the links and RDMA verbs out
```

`gaudium --doctor` exits `0` when all checks pass, `2` when advisory warnings are reported, and
`1` when a wedged `D`-state holder blocks opening `/dev/accel/accel*`.

### A first test of the card, without a model

```bash
gaudium --own-card-lock --doctor --on-card build/kernels
```

After the checks above this opens the card the way the engines do and calculates once: the matrix engines multiply
256 rows of BF16 numbers with a matrix of 1,024 columns into FP32 scores, and one of the engine's own kernels rounds them
to BF16 and picks the largest score of each row on the TPC cores. It does so twice with different numbers and compares every
FP32 score, every rounded score and every pick with the host's, bit for bit. Leave out `--own-card-lock` where a card queue hands out the card.

| A pass shows | A pass does not show |
|---|---|
| The driver opens the card, and the stock firmware takes work | The speed of the card |
| The one kernel it uses, `direct_f32_rows_gaudi2.o`, belongs to this version, and the TPC cores run it | The other kernels of the folder: a load checks those it needs |
| The matrix engines and the TPC cores work one behind the other | Every engine and core at full load |
| Copies to the card and back arrive whole | All of the card's memory: it uses under 4 MiB |
| The card closes again cleanly | Links to other cards, NIC firmware (`--nic-selftest`), or that a model fits: its load tells that |

It exits `1` when the calculation fails, or before it opens the card when the checks above block the open.

---

## 1. Kernel 6.8+ Requires `iommu=pt` (Identity IOMMU Domain)

On Linux kernel **6.8 and newer** (including Ubuntu 24.04, Ubuntu 22.04.5 HWE, and 7.x kernels),
configure the kernel with IOMMU passthrough mode (`iommu=pt`) alongside hardware IOMMU enablement
(`intel_iommu=on` on Intel CPUs or `amd_iommu=on` on AMD CPUs).

**Why this matters (hardware and driver evidence):**
- The `habanalabs` kernel driver enables host-resident Protected MMU (PMMU) page tables for
  Gaudi 2 (`prop->pmmu.host_resident = 1`) and registers `dma_alloc_coherent` chunks in the
  host-resident page-table pool (`drivers/accel/habanalabs/common/mmu/mmu.c :: hl_mmu_hr_init()`,
  passing `(phys_addr_t) dma_addr` to `gen_pool_add_virt()`, Tier B kernel source).
- Under a translated IOMMU domain (`DMA` / `DMA-FQ`), IOVA DMA addresses differ from physical
  addresses and incur IOMMU page-table walks on every host-to-device DMA transfer. Intel's Gaudi
  installation guide requires `iommu=pt` on kernel 6.8+ (Tier B vendor documentation); without
  passthrough, translated domains can trigger page-table corruption, kernel panics during device
  acquire, or degraded H2D throughput.

**Configuration (`/etc/default/grub`):**

```text
# Intel host:
GRUB_CMDLINE_LINUX_DEFAULT="quiet intel_iommu=on iommu=pt"

# AMD host:
GRUB_CMDLINE_LINUX_DEFAULT="quiet amd_iommu=on iommu=pt"
```

Apply and reboot:

```bash
sudo update-grub && sudo reboot
```

**Verification:**

```bash
grep -oE 'iommu=[^ ]+|iommu\.passthrough=[^ ]+' /proc/cmdline
cat /sys/class/accel/accel0/device/iommu_group/type   # expected: identity
```

Gaudium's startup preflight and `gaudium --doctor` check both `/proc/cmdline` and
`/sys/class/accel/accel*/device/iommu_group/type` (falling back to
`/sys/kernel/iommu_groups/*/type`) on kernels >= 6.8 and warn if a translated (`DMA` / `DMA-FQ`)
domain is active or `iommu=pt` is absent.

---

## 2. Clean Shutdown & Avoiding Wedged `D`-State Holders

Only one process may open `/dev/accel/accel0` at a time. When stopping Gaudium, **always send
`SIGTERM` (`systemctl stop gaudium` or `Ctrl-C`) and allow graceful teardown**.

- **Do not use `kill -9` (`SIGKILL`) or `docker rm -f`** against an active card-holding process.
  Force-killing a process while `habanalabs` is tearing down pinned host memory (`synHostMap`),
  in-flight launches, or RDMA completion queues can leave a kernel thread or task stuck
  uninterruptibly in `D` state holding `/dev/accel/accel*` until driver teardown completes or the
  host is rebooted.
- The packaged systemd unit (`packaging/linux/gaudium.service`) sets `TimeoutStopSec=360` so
  Gaudium can drain streams and release the device cleanly before systemd escalates.
- Before calling `synInitialize` or `synDeviceAcquireByDeviceType`, Gaudium scans
  `/proc/<pid>/fd/*` and `/proc/<pid>/stat` for any other process holding `/dev/accel/accel<N>`
  (ignoring control-only `/dev/accel/accel_controlD*` tools such as `hl-smi`). If a holder is in
  `D` state, Gaudium refuses immediately with the wedged PID, process name, device path, and
  state rather than hanging or crashing both openers.

---

## 3. `/dev/infiniband/uverbs*`, `--no-comm-layer`, and `pcs_link_toggles`

### RDMA Verbs (`/dev/infiniband/uverbs*`) in Containers and Bare Metal

A model on several cards that exchange over their network links opens InfiniBand/RDMA user verbs
(`/dev/infiniband/uverbs*`): load `habanalabs_ib` and `ib_uverbs` on the host, give the service user read/write
permission on them, and pass `/dev/infiniband` to a container (via `habana-container-runtime` or
`--device /dev/infiniband`).

A model on one card needs none of it. `gaudium --no-comm-layer --doctor` leaves these checks out. On `--serve` and
`--generate` the option has no effect and says so.

### Scale-Out NIC Link Stability (`pcs_link_toggles`)

The Gaudi 2 NIC driver exposes Physical Coding Sublayer (PCS) link-flap counters under:

```text
/sys/class/infiniband/hbl_*/ports/*/hw_counters/pcs_link_toggles
```

In `habanalabs_cn` (`hbl_cn_get_port_toggle_cnt`, Tier B kernel driver), the initial port bring-up
toggle is subtracted, so a healthy steady link reports `0`. Nonzero values indicate link flapping
on active scale-out links (cabling, optics, or switch port negotiation).

- `gaudium --doctor` inspects `pcs_link_toggles` across all `hbl_*` ports.
- Normal startup skips `pcs_link_toggles` polling because each sysfs counter read queries the NIC
  firmware (~100 ms per port wave), keeping normal startup latency unaffected.
- With `--no-comm-layer`, both `/dev/infiniband/uverbs*` and `pcs_link_toggles` checks are
  skipped cleanly so single-card hosts with unattached NIC ports do not report false warnings.

---

## 4. Recommended Production Host Settings

These settings improve memory-pinning stability, checkpoint load throughput, and
HTTP/SSE serving latency on dedicated Gaudi 2 Linux hosts.

### Memory, HugePages, and Pinning

| Setting | Recommended Value | Why |
|---|---|---|
| `LimitMEMLOCK` / `ulimit -l` | `unlimited` (`infinity`) | Required for long-term DMA page pins (already set in `gaudium.service`). |
| `LimitNOFILE` | `>= 65536` | Supports concurrent HTTP/SSE connections, model shards, and cached recipes (already set in `gaudium.service`). |
| `vm.swappiness` | `1` | Discourages swapping resident weights, host KV prefix caches, and pinned-staging buffers while retaining emergency reclaim. |
| `vm.max_map_count` | `262144` (or higher) | Prevents `ENOMEM` when memory-mapping multi-shard checkpoints, recipe caches, and segmented 1 GiB host-pinned extents. |
| `vm.nr_hugepages` / `vm.nr_overcommit_hugepages` | Size to workload (e.g. `vm.nr_hugepages=40000` per Intel's Gaudi guide for static 2 MiB pools, or `vm.nr_overcommit_hugepages=<N>` to permit dynamic surplus huge pages without permanently locking RAM) | Intel's Gaudi installation guide (Tier B) recommends huge pages for SynapseAI/HCCL host pools to reduce TLB misses and fragmentation. On single-card Gaudium hosts where memory is shared with host KV caches or host vision, `vm.nr_overcommit_hugepages` lets huge-page allocations grow on demand up to a cap instead of pre-reserving tens of GiB permanently. |
| Transparent Huge Pages (`enabled` / `defrag`) | `enabled=always` (or `madvise`), `defrag=defer+madvise` | Reduces TLB pressure on large anonymous host buffers without causing synchronous allocation compaction stalls (`defer+madvise` delegates background defrag to `khugepaged`). |

> **Note on stalls while pinning:** keeping `vm.swappiness=1` and
> avoiding severe host memory pressure prevents long-term pins from stalling while migrating pages
> out of movable/CMA pageblocks.

### A free 2 MiB block for each open of the card

Each time the card opens, the driver allocates 2 MiB of host memory in one piece for its command buffer pool. A host with
plenty of free memory can have none in one piece, most often after a large checkpoint filled the page cache. The open then
fails with `Cannot allocate memory`, and the kernel log says `page allocation failure: order:9` and `Failed to create
context -12`. The engines try such an open again a few times. This is not a shortage of the card's HBM.

`gaudium --doctor` and the log line `free host blocks of 2 MiB or more before the card opens` show the free blocks per
memory node, and warn when none is listed:

- They count the kernel's free lists (`/proc/buddyinfo`) from the order that holds 2 MiB: 9 with 4 KiB pages, 5 with
  64 KiB pages.
- They count the memory nodes this process may use (`Mems_allowed_list`), and there only the zone `Normal`. The kernel
  keeps a reserve of `DMA` and `DMA32` back, so large blocks listed there may be out of reach.
- It is a snapshot and stops nothing. With no block listed an open can still succeed, as the kernel may free one in time
  or take one from a lower zone. With blocks listed it can still fail, as another process may take them. If the lists
  cannot be read, the report says `not known` and does not warn.

### CPU Governor, NVMe Storage, and HTTP/SSE Networking

| Subsystem | Recommended Value | Why |
|---|---|---|
| CPU frequency governor | `performance` | Avoids frequency ramp-up jitter during token decode dispatch and host-side sampling/tokenization (recommended in Intel's Gaudi host setup docs, Tier B). Under `schedutil` the engine asks for the full clock of its own threads (`gaudium/base/src/host_clock.rs`); a host-picked token then costs the work, not the ramp. |
| NVMe I/O scheduler | `none` | Eliminates software queue-scheduling overhead on multi-queue NVMe devices. |
| NVMe `read_ahead_kb` | `1024`–`4096` (on buffered reads) | Improves sequential checkpoint read-ahead when reading weight shards through the page cache (note: Gaudium reads cold weight bytes via direct I/O unless `GAUDIUM_UPLOAD_DIRECT=0`). |
| TCP queuing discipline & congestion control | `net.core.default_qdisc=fq`, `net.ipv4.tcp_congestion_control=bbr` | Smoother pacing and lower tail latency for streaming HTTP/SSE token responses. |

### Example `/etc/sysctl.d/99-gaudium.conf`

```ini
# Memory & mapping limits
vm.swappiness = 1
vm.max_map_count = 262144
# Optional: allow dynamic surplus 2 MiB huge pages (e.g. 16384 = up to 32 GiB)
# or set static vm.nr_hugepages per Intel's Gaudi guide for multi-card HCCL workloads.
vm.nr_overcommit_hugepages = 16384

# HTTP/SSE serving network pacing
net.core.default_qdisc = fq
net.ipv4.tcp_congestion_control = bbr
```

Apply sysctls:

```bash
sudo sysctl --system
```

Apply THP, CPU governor, and NVMe tuning (persist via `tmpfiles.d` / `udev` rules as appropriate
for your distribution):

```bash
# Transparent Huge Pages
echo always        | sudo tee /sys/kernel/mm/transparent_hugepage/enabled
echo defer+madvise | sudo tee /sys/kernel/mm/transparent_hugepage/defrag

# CPU governor
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
  [ -w "$g" ] && echo performance | sudo tee "$g" >/dev/null
done

# NVMe scheduler and read-ahead (replace nvme0n1 with your model storage device)
echo none | sudo tee /sys/block/nvme0n1/queue/scheduler
echo 2048 | sudo tee /sys/block/nvme0n1/queue/read_ahead_kb
```
