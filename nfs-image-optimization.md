# NFS-Backed Container Images on Large Training Clusters: Problems & Solutions

## The Problem

On large GPU training clusters using NFS-backed storage, container images (often 10-50GB+ for ML workloads with CUDA, PyTorch, model weights, etc.) create severe operational pain:

1. **Every node pulls the full image to NFS** — N nodes = N copies of multi-GB layers written through NFS
2. **Failed/interrupted pulls leave orphaned layers** that standard Kubernetes GC may not clean up
3. **NFS is fundamentally unsuited for container runtime operations** — overlay filesystems, `mknod`, hardlinks, and concurrent random I/O all perform poorly or fail outright on NFS
4. **Kubelet image GC is threshold-based, not proactive** — orphaned images linger until disk pressure hits 85%

---

## 1. The NFS + Container Runtime Mismatch

### How containerd stores images

Containerd uses two main storage areas under `/var/lib/containerd/`:

- **Content store** (`io.containerd.content.v1.content`): Raw compressed blobs (tar+gzip layers, manifests, configs), content-addressable by digest
- **Snapshotter** (`io.containerd.snapshotter.v1.overlayfs`): Unpacked layer filesystems in parent-child chains. Each layer becomes a committed snapshot directory
- **Metadata** (`io.containerd.metadata.v1.bolt/meta.db`): BoltDB database with image metadata, content refs, snapshot metadata. Uses **exclusive file locks** for writes

Key detail: containerd keeps **dual copies** of each layer — compressed blob in content store + extracted filesystem in snapshotter — roughly doubling per-image disk usage. A 50GB image can consume 70-100GB+.

### Why containerd/CRI-O fail on NFS

- **OverlayFS is incompatible with NFS** ([containerd#6273](https://github.com/containerd/containerd/issues/6273)): OverlayFS requires `xattr`, `d_type`, and hardlink/symlink semantics that NFS doesn't support. Pulls fail with `"failed to convert; operation not supported"` and `"lsetxattr /: operation not supported"`. This is a **hard incompatibility** — not a performance issue, a total failure.
- **BoltDB metadata + NFS = corruption risk** ([containerd#8790](https://github.com/containerd/containerd/issues/8790)): BoltDB relies on POSIX advisory file locks (`flock`/`fcntl`) which are notoriously unreliable on NFS. Running BoltDB on NFS risks database corruption, hangs (`"waiting for response from boltdb open"`), and deadlocks. Even on local filesystems there are known deadlock issues during concurrent pulls — NFS makes this dramatically worse.
- **The `native` snapshotter is the only NFS-viable option, but prohibitively slow**: Uses plain file copies instead of overlay mounts. For 10-50GB ML images, the copy overhead is impractical.
- **Stale file handles** ([kubernetes#75918](https://github.com/kubernetes/kubernetes/issues/75918)): When NFS server restarts or files are removed server-side, clients get `ESTALE` errors. OverlayFS mount points referencing stale NFS handles produce cascading failures.
- **Thundering herd on pull storms**: Hundreds of GPU nodes pulling the same image simultaneously serializes all metadata operations through a single NFS-backed BoltDB file, creating cluster-wide lock contention.
- **imagefs miscalculation** ([kubernetes#98935](https://github.com/kubernetes/kubernetes/issues/98935)): When containerd spans two filesystems, kubelet miscalculates disk usage, breaking eviction logic.

### What happens during a failed pull

The pull process: resolve manifest → fetch layers in parallel → unpack layers **sequentially** → register image in metadata DB. Failure at any stage leaves debris:

- **Download resumption is broken in practice** ([containerd#1526](https://github.com/containerd/containerd/issues/1526)): Content store was designed to support resuming partial downloads, but after cancellation, downloads restart from near-zero rather than resuming.
- **Cancelled pulls discard ALL progress** ([moby#26146](https://github.com/moby/moby/issues/26146)): All layers from the cancelled attempt are discarded and must be re-pulled from scratch. If you never have a stable connection long enough for the full image, you cannot pull it at all.
- **Power interruption corrupts snapshot state** ([moby#42964](https://github.com/moby/moby/issues/42964)): If interrupted during layer 4+ extraction, subsequent pulls fail with `"error creating overlay mount"` due to inconsistent snapshot/content store state.
- **Snapshot-without-content bug** ([moby#49784](https://github.com/moby/moby/issues/49784)): If a snapshot exists but the corresponding content blob is missing (e.g., after partial cleanup), containerd skips re-pulling the content, leaving the image permanently broken.
- **Pull hangs under network issues** ([containerd#11650](https://github.com/containerd/containerd/issues/11650)): Pulls can hang for an hour+ because timeout logic only triggers on zero progress, not slow progress.
- Orphaned artifacts are **invisible to `crictl rmi --prune`** and can only be found via `ctr content ls` / `ctr snapshots ls`
- **On NFS**, all failure modes are amplified: unreliable locking makes BoltDB metadata inconsistent, stale handles make partially-extracted snapshots inaccessible, and lack of atomic rename guarantees breaks content store integrity assumptions

### Sequential unpacking bottleneck

Containerd fetches layers in parallel but unpacks them **sequentially** (each layer must be applied on top of the previous). A [parallel unpacking proposal](https://github.com/containerd/containerd/issues/8881) showed **3x improvement** (120s → 40s) for a 5.4GB DL image. For 50GB images, this bottleneck is severe. Microsoft built [`mpi-stage`](https://techcommunity.microsoft.com/blog/azurehighperformancecomputingblog/mpi-stage-high-performance-file-distribution-for-hpc-clusters/4484366) specifically to address pull storms using MPI broadcast for efficient file distribution.

---

## 2. Kubernetes Image Garbage Collection Limitations

### How kubelet GC works

| Setting | Default | Behavior |
|---------|---------|----------|
| `imageGCHighThresholdPercent` | 85% | Triggers GC when imagefs exceeds this |
| `imageGCLowThresholdPercent` | 80% | GC stops when usage drops below this |
| `imageMinimumGCAge` | 2m | Won't delete images younger than this |
| `imageMaximumGCAge` | 0 (disabled) | Time-based GC, available since k8s 1.30 |

### Key limitations for large images on NFS

- **Reactive, not proactive**: GC only fires when disk hits 85%. With 50GB images, you can blow past thresholds before GC runs (it checks every 5 minutes). The default `evictionHard` for `imagefs.available` is also 15% (85% usage), so GC and hard eviction trigger at the same point — zero headroom.
- **Can't free enough space** ([kubernetes#71869](https://github.com/kubernetes/kubernetes/issues/71869)): Common error `failed to garbage collect required amount of images. Wanted to free X bytes, but freed 0 bytes` — happens when all images are in use or when the runtime can't identify orphaned layers.
- **Doesn't track across kubelet restarts**: If kubelet restarts, `imageMaximumGCAge` timer resets, so images wait the full duration again.
- **Doesn't clean partial pulls**: Kubelet GC only knows about complete images registered with CRI. Partial layers from failed pulls are invisible to it.
- **DiskPressure stuck state** ([kubernetes#99094](https://github.com/kubernetes/kubernetes/issues/99094)): When `imagefs.minReclaim` is set, kubelet compares available space against the wrong threshold, gets stuck in DiskPressure, fixable only by restarting kubelet.
- **Pause image gets GC'd** ([kubernetes#81756](https://github.com/kubernetes/kubernetes/issues/81756)): Under disk pressure, kubelet can delete the sandbox/pause image, which may be unpullable from private registries.
- **Multi-repo tag bug** ([kubernetes#70238](https://github.com/kubernetes/kubernetes/issues/70238)): When an image is tagged in multiple repos on the same node, GC fails to remove orphaned layers due to multi-repo reference handling.
- **Stopped container references** ([kubernetes#54440](https://github.com/kubernetes/kubernetes/issues/54440)): Image GC tries to remove images still referenced by stopped containers, producing errors — images are orphaned from a running-workload perspective but the runtime won't release them.

### Containerd-specific partial pull issues

- **Orphaned layers from failed pulls** ([containerd#10548](https://github.com/containerd/containerd/issues/10548)): Partial layers persist under `/var/lib/containerd/io.containerd.snapshotter.v1.overlayfs` and `/var/lib/containerd/io.containerd.content.v1.content`. They don't appear in `ctr images ls`, `ctr leases ls`, or `ctr snapshots ls`. Standard cleanup tools can't find them.
- **Dual storage during unpack** ([containerd#4249](https://github.com/containerd/containerd/issues/4249)): Unlike Docker (layer-by-layer), containerd unpacks ALL layers before cleanup. A 12GB compressed image needs ~24GB during pull (compressed + uncompressed), often causing `no space left on device` on constrained nodes.
- **Silent removal failure** ([containerd#7698](https://github.com/containerd/containerd/issues/7698)): Containerd reports image removal as successful but only removes repoTags — image persists in the store. Requires containerd restart to actually remove.
- **cadvisor metrics disappear**: cadvisor occasionally stops reporting disk metrics, so kubelet never triggers GC. Only a kubelet restart fixes this.

### Containerd vs CRI-O GC comparison

| Aspect | containerd | CRI-O |
|--------|-----------|-------|
| GC mechanism | Content-store mark-and-sweep with labels/leases | Relies entirely on kubelet GC decisions |
| Partial pull cleanup | Known issue — orphaned layers persist ([#10548](https://github.com/containerd/containerd/issues/10548)) | Less documented; overlay accumulation possible |
| Layer storage | Stores both compressed blobs and unpacked snapshots | Uses containers/storage with overlay driver |
| Image pinning | Supported since v1.7 via `io.cri-containerd.pinned=pinned` label | Not natively supported |
| GC scheduling | Built-in daily GC scheduler (configurable in `config.toml`) | No independent GC; depends on kubelet 5-min cycle |
| Dedup option | `discard_unpacked_layers=true` to drop compressed blobs after unpack | Overlay driver handles natively |
| Manual cleanup | `ctr -n k8s.io images rm` / `ctr -n k8s.io snapshot rm` | `crictl rmi --prune` or `podman system reset` |

### `imageMaximumGCAge` (KEP-4210)

- Available since k8s 1.30, graduating to **Stable in k8s 1.35**
- Set via kubelet config: `imageMaximumGCAge: 24h` (or `72h`, etc.)
- Deletes unused images after the specified duration **regardless of disk usage**
- Default is `0` (disabled) — must be explicitly configured
- **Caveat**: Age tracking resets on kubelet restart
- **Risk**: Setting too low can cause frequently-used images (e.g., weekly cronjobs) to be deleted and re-pulled

### Recommendations for GC tuning

- Enable `imageMaximumGCAge: 24h` (k8s 1.30+) — proactively clean unused images
- Lower `imageGCHighThresholdPercent` to 70-75% for large-image workloads
- Enable containerd's `discard_unpacked_layers = true` to halve storage during pulls
- Run periodic `crictl rmi --prune` via a DaemonSet or CronJob as a safety net
- For orphaned content/snapshots from partial pulls, consider periodic `ctr -n k8s.io content ls` audits
- Monitor for cadvisor metric gaps that can silently disable GC

---

## 3. Solutions: Avoid Full Image Pulls Entirely

### 3a. Lazy Pulling / Image Streaming

These technologies let containers **start before the full image is downloaded**, fetching layers on-demand:

| Technology | Conversion Required? | P2P Support | Runtime Backend | Notes |
|-----------|---------------------|-------------|-----------------|-------|
| **[eStargz](https://github.com/containerd/stargz-snapshotter)** | Yes (but OCI-compatible) | No | FUSE | Mature, part of containerd project. K3s supports via `--snapshotter=estargz` |
| **[Nydus](https://github.com/containerd/nydus-snapshotter)** | Yes (or use zran for OCI) | Yes (Dragonfly) | FUSE, virtiofs, EROFS | CNCF project, used at Ant Group across 10K+ nodes |
| **[SOCI](https://www.buildbuddy.io/blog/image-streaming/)** | No (indexing only) | No | FUSE | AWS-backed, native on Bottlerocket/EKS. No image conversion needed |
| **[OverlayBD](https://github.com/containerd/overlaybd)** | Yes | No | Block device | Block-level, niche adoption |
| **[zstd:chunked](https://www.redhat.com/en/blog/faster-container-image-pulls)** | Build-time flag | No | Native (CRI-O/Podman) | Partial pull (not lazy). Up to 90% faster pulls. Fedora default. Not supported natively in containerd |

**Impact**: HelloBench studies show image pulling = 76% of container startup time. Lazy pulling reduces this to near-zero — BuildBuddy reported **pull latency dropping from ~30s to ~4s** with SOCI.

**SOCI parallel pull mode** (August 2025): Adds parallelization across download and unpacking phases, specifically targeting AI/ML images. At re:Invent 2025, AWS reported SOCI parallel pull + multi-NIC networking **reduced pod scheduling-to-running time by 3x** for 35GB+ training images (Anthropic), saving ~5 min P50 across thousands of servers. Grab's production tuning: increasing `concurrent_download_chunk_size` from 8MB to 16MB cut fresh-node pull from 60s to 24s (60% improvement).

**GKE Image Streaming**: Google's proprietary equivalent — mounts image data via a remote filesystem with multi-tier caching. Containers go to Running in seconds regardless of image size. Free on GKE Standard. **Not available outside GKE** (tightly coupled to Artifact Registry infrastructure).

**Key tradeoff**: Lazy pulling redistributes download time from startup to runtime. For ML workloads that access most image content immediately at startup, SOCI's parallel pull or pre-pulling may be more effective than pure lazy loading.

**Best fit for your case**: **SOCI** if on AWS/EKS (no conversion, native support, parallel pull for large images). **Nydus** if self-managed and you want P2P + lazy pulling. **zstd:chunked** if using CRI-O/Podman (build-time only change, 90% faster pulls).

### 3b. P2P Image Distribution

Instead of every node pulling from a central registry over NFS, distribute images peer-to-peer within the cluster:

- **[Spegel](https://spegel.dev/)** — Stateless cluster-local OCI registry mirror. Deployed as a DaemonSet, every node acts as a pull-only OCI registry. Peers discover each other and advertise available images. Image pulls that took 21s dropped to <1ms when served from a peer. **Embedded in K3s and RKE2** natively. 3,300+ GitHub stars. **Limitation**: Only helps when at least one node already has the image — doesn't help with first pull of a new image.

- **[Dragonfly](https://d7y.io/)** — CNCF **Graduated** project. Supernode-coordinated P2P distribution for images and files. Integrates with Nydus for lazy pulling + P2P delivery. Production scale: Alibaba (Singles' Day), Ant Group (10K+ nodes), Datadog (daemonset startup from 5 min to seconds). Now also used for **LLM model distribution**. More complex than Spegel but actively maintained with growing ecosystem.

- **[Kraken](https://github.com/uber/kraken)** — Uber's P2P Docker registry. 1M+ blobs/day, 20K blobs of 100MB-1GB distributed in <30s, 15K+ hosts per cluster. **Largely unmaintained** — last release May 2020. Not recommended for new deployments.

### 3c. Pre-pulling and Caching

- **[kube-fledged](https://github.com/senthilrch/kube-fledged)** — Kubernetes operator with CRUD APIs for managing image cache lifecycle across specific nodes. Define which images should be cached where.
- **[kube-image-keeper (kuik)](https://enix.io/en/blog/cache-image-docker-kubernetes/)** — Caches any image pulled at least once, ensuring it stays available even if the upstream registry goes down.
- **[k8s-image-pre-puller](https://github.com/Cdayz/k8s-image-pre-puller)** — Operator with `PrePullImage` CRD; supports `nodeSelector` (e.g., GPU nodes only) to avoid pulling 30GB ML images to non-GPU nodes.
- **DaemonSet pre-pull pattern** — Simple DaemonSet with init containers that pull target images, then a `pause` container keeps the pod alive. Resource cost: `(memory limit) x (number of images) x (number of nodes)`. Crude but effective.

**Note for ML training**: Pre-pulling is especially relevant because large ML images are accessed almost entirely at startup (Python imports, CUDA libs, model weights), which limits the benefit of lazy pulling. A `nodeSelector`-based pre-puller targeting GPU nodes is often the most practical first step.

---

## 4. Architectural Alternatives to NFS for the Image Store

### 4a. Separate containerd root onto local SSD (Recommended first step)

The single most impactful change: **mount a local SSD/NVMe at `/var/lib/containerd`** and keep NFS only for training data PVCs.

Containerd's `config.toml` supports this directly:

```toml
# /etc/containerd/config.toml
[plugins."io.containerd.grpc.v1.cri"]
  root = "/local-ssd/containerd"    # images on local NVMe
  state = "/run/containerd"          # runtime state in tmpfs
```

```
Node architecture:
  /var/lib/containerd  →  local NVMe (imagefs)
  /var/lib/kubelet     →  local NVMe (nodefs)
  /mnt/training-data   →  NFS PVC (training data only)
```

This gives you:
- Fast local I/O for image pulls and container layer operations
- No NFS filesystem compatibility issues with overlay/snapshotter
- Proper kubelet eviction behavior (imagefs and nodefs on real local filesystems)
- NFS only used for what it's good at: shared read-heavy data access

**Critical**: OverlayFS does not work on NFS. Placing containerd's root on NFS causes overlay mount failures. The `upperdir` and `workdir` require a local POSIX filesystem (ext4/XFS). Even `lowerdir` (read-only layers) on NFS is unsupported by containerd/CRI-O — use lazy-pull snapshotters or CVMFS instead.

**Kubelet filesystem caveat**: Kubelet only supports two filesystems (`imagefs` and `nodefs`). Pod logs and emptyDir must share one of them. Placing pod logs on a separate filesystem from emptyDir breaks eviction logic — the node enters a limbo state instead of evicting faulty pods.

### 4b. CVMFS (CernVM File System)

Used extensively in HPC (CERN, ATLAS experiment, ~100K worldwide clients, 1B+ files) for distributing container images efficiently:

- Content-addressed, deduplicating, HTTP-based distribution
- Images stored unpacked on CVMFS and mounted read-only into containers
- **Containerd snapshotter plugin** (`cvmfs-snapshotter`): Assembles image layers from CVMFS, enables lazy pulling — containers start before entire image is locally available
- Kubernetes integration via CSI plugin or DaemonSet
- **Hierarchical caching**: Proxy servers at site level, "alien cache" mode for HPC cluster filesystems, offline preload mode
- **`unpacked.cern.ch`**: Public repository hosting pre-unpacked container images
- **Caveat**: [Running CVMFS client on one server and exporting via NFS is explicitly not recommended](https://cvmfs.readthedocs.io/en/latest/cpt-containers.html) — each node should run its own CVMFS client
- **vs stargz-snapshotter**: CVMFS scales better for large distributed clusters with third-party caches; stargz requires all clients to fetch from central registry

### 4c. Singularity/Apptainer with SquashFS

Common in HPC, less so in Kubernetes-native environments:

- Container images packaged as single `.sif` files (SquashFS internally)
- Can be stored on NFS and mounted directly — no unpacking/extraction needed
- **Dramatically reduces NFS metadata I/O** (one file open vs thousands of layer files)
- SquashFS images are compressed, read-only, and proven at 50-300GB scale (ATLAS "fat containers")
- Rootless since Apptainer 1.1.0 (squashfuse image driver)
- **Performance**: Kernel squashfs provides ~16x more IOPS than squashfuse for random reads. squashfuse is single-threaded — large Python imports may see penalties
- Kubernetes integration requires [Singularity CRI](https://github.com/sylabs/singularity-cri) or sidecar pattern
- **Best for Slurm-based clusters** — native Slurm integration, not Kubernetes-native

### 4d. NVIDIA Enroot (Slurm/HPC clusters)

Purpose-built for GPU training workloads on shared filesystems:

- Converts Docker/OCI images to squashfs: `enroot import docker://nvcr.io/nvidia/pytorch:latest` → `.sqsh` file
- Creates unprivileged sandboxes: `enroot create --name mycontainer image.sqsh`
- **Slurm integration** via [Pyxis](https://github.com/NVIDIA/pyxis) plugin: `srun --container-image=image.sqsh`
- Fully unprivileged, no daemon, multi-user capable
- **Caveat**: Direct `srun --container-image` unsquashes on every launch (~7 min for large PyTorch images). Pre-creating containers avoids this.

### 4e. Registry architecture improvements

Instead of nodes pulling from a remote registry over NFS:

- **[Harbor](https://goharbor.io/)** (CNCF Graduated) — Full-featured registry with **proxy cache** mode: first request pulls from upstream, stores locally, subsequent pulls served from cache. Supports Docker Hub, Quay, GCR, ECR as upstream. Kubernetes integration via containerd mirror config or mutating webhooks for automatic image URL rewriting. Key for Docker Hub rate limit mitigation.
- **[Zot](https://zotregistry.dev/)** — Lightweight, OCI-native registry with pull-through cache. Simpler than Harbor; good for minimal infrastructure.
- **Per-rack/zone mirrors** to reduce network hops
- **Pre-baked node images / golden AMIs** — bake common base images (CUDA, PyTorch base) into the node OS image so they never need to be pulled
- **Note**: CRI-O/Podman's `additionalimagestore` feature can mount a shared read-only image store, but containerd does not support this. No production-ready NFS-backed snapshotter exists for containerd.

---

## 5. Decision Matrix

| Approach | Complexity | Impact | Works with NFS? | Requires image changes? | Scheduler |
|----------|-----------|--------|-----------------|------------------------|-----------|
| Move containerd root to local SSD | Low | High | Eliminates NFS for images | No | Kubernetes |
| Enable imageMaximumGCAge | Low | Medium | Yes | No | Kubernetes |
| Spegel (P2P mirror) | Low-Medium | High | N/A (local) | No | Kubernetes |
| SOCI lazy pulling | Medium | Very High | N/A (on-demand fetch) | No (indexing only) | Kubernetes |
| Nydus + Dragonfly | Medium-High | Very High | N/A | Yes (or use zran) | Kubernetes |
| Pre-pull DaemonSet | Low | Medium | Yes | No | Kubernetes |
| CVMFS + snapshotter | High | High | Via CVMFS cache | Yes (repackage) | Kubernetes |
| Singularity/SquashFS | Medium | High | Yes (designed for it) | Yes (convert to SIF) | Slurm |
| NVIDIA Enroot + Pyxis | Medium | High | Yes (squashfs on NFS) | Yes (convert to .sqsh) | Slurm |
| Pre-baked node images | Medium | High | Eliminates pull entirely | No | Any |

---

## 6. Image Size Optimization & Pull Tuning

### Reducing ML image sizes

A naive PyTorch + CUDA image can reach ~7.6 GB. Key optimizations:

- **Multi-stage builds**: Separate build-time (`cuda-devel`, compilers) from runtime. Copy only needed artifacts → ~45% reduction (6.88 GB → 3.82 GB)
- **PyTorch wheels bundle CUDA runtime**: You may not need `nvidia/cuda:runtime` at all. PyTorch pip wheels include CUDA, cuDNN, and NCCL. Start from plain Ubuntu/Debian base.
- **Use `pip install --no-cache-dir`** with correct wheel index URL (e.g., `+cu121`) → ~62% reduction (down to ~2.9 GB)
- **Don't bake model weights into images**: Mount via PV or download at runtime
- **Standardize base images**: Use 2-3 common CUDA/PyTorch bases across teams so layer-level deduplication is maximized
- **Clean aggressively**: Remove `.pyc`, test dirs from `site-packages`, apt lists, pip cache

### Pull parallelism settings

Default: `serializeImagePulls: true` — kubelet pulls images one at a time per node. One large ML image blocks all other pod starts.

```yaml
# kubelet config (k8s 1.27+)
serializeImagePulls: false
maxParallelImagePulls: 5    # Must set serializeImagePulls: false if >= 2
```

For GPU training clusters with 10-30GB images, `maxParallelImagePulls: 2-5` balances network saturation against startup speed. Note: this is per-node — 100 nodes still pull from the registry simultaneously (P2P solutions address that).

### Ephemeral storage management

- **Set ephemeral storage requests and limits** on training pods with 20-30% buffer above actual usage
- **Separate imagefs onto its own disk/partition** — critical when ML images are 10-30GB and checkpoints can be hundreds of GB
- **Set higher imagefs thresholds** (e.g., 15-20% available) since a single ML image GC might not free enough space
- **Use ResourceQuotas** per namespace to prevent one team from filling imagefs
- **Checkpoint to persistent storage** (PV) — ephemeral storage is lost on eviction, and GPU training jobs are expensive to restart
- Note: QoS classification does NOT apply to ephemeral storage eviction

### What big orgs do

- **Meta** (600K+ GPUs): Layered stack — drivers/firmware baked into host (slow rolling upgrades), CUDA/frameworks in job containers (fluid restarts). Every component kept consistent across the cluster.
- **NVIDIA NGC**: Monthly-optimized containers for PyTorch/TensorFlow/NeMo with CVE scanning. `runtime` vs `devel` variants — use `runtime` for production.
- **Google**: Pioneered Stargz format, GKE Image Streaming, supports Slurm via Cluster Toolkit for HPC-style training.

---

## 7. Recommended Strategy (Prioritized)

**Immediate wins (do now):**
1. **Move `/var/lib/containerd` to local NVMe/SSD** — eliminates the root cause of NFS+containerd conflicts
2. **Tune kubelet GC** — enable `imageMaximumGCAge: 24h`, lower `imageGCHighThresholdPercent` to 70%
3. **Deploy Spegel** — zero-config P2P image sharing so only one node needs to pull from the external registry

**Medium-term (evaluate and pilot):**
4. **Adopt SOCI or Nydus lazy pulling** — eliminates the "must download entire 50GB image before starting" problem
5. **Set up an in-cluster registry mirror** (Harbor or Zot) to reduce external pulls

**Long-term (for very large scale):**
6. **Dragonfly P2P distribution** — if cluster is 100+ nodes and image churn is high
7. **Pre-baked node images** — bake CUDA/PyTorch base layers into node OS images
8. **Evaluate CVMFS or SquashFS** — if you're in an HPC-adjacent environment

---

## 7. Platform-Specific Recommendations

### AWS / EKS
1. **SOCI with parallel pull mode** — no image conversion, native Bottlerocket/EKS support, purpose-built for 35GB+ AI/ML images
2. **Pre-pulling via DaemonSet** with GPU `nodeSelector` for repeatedly-used images
3. **Spegel** to avoid redundant pulls across nodes after first pull

### Self-managed / Multi-cloud Kubernetes
1. **Nydus + Dragonfly** — P2P distribution with lazy pulling (strongest combined solution)
2. **Harbor** as pull-through cache to reduce external registry load and rate limits
3. **Spegel** for intra-cluster sharing

### GKE
1. **GKE Image Streaming** (zero-config, automatic, free)
2. **Spegel** for cross-node sharing, **Harbor** for rate limit protection

### Slurm / HPC
1. **NVIDIA Enroot + Pyxis** — purpose-built for GPU training on shared filesystems
2. **Apptainer/Singularity** with SIF on NFS — proven at 50-300GB scale
3. **CVMFS** for multi-site software distribution

### Edge / Air-gapped
1. **Spegel** (embedded in K3s) for peer-to-peer within cluster
2. **eStargz** with K3s snapshotter support for lazy pulling
3. **Harbor** or **Zot** as local registry cache

### By cluster size

| Cluster Size | Recommended Approach |
|---|---|
| **<50 nodes** | Golden AMI with pre-pulled images + local registry mirror + `serializeImagePulls: false` |
| **50-500 nodes** | Above + Spegel for P2P sharing + kube-fledged for image cache management |
| **500-5000 nodes** | Harbor + Dragonfly P2P per zone + eStargz/SOCI lazy pulling + separate imagefs |
| **5000+ nodes** | Dragonfly at scale + golden AMIs + layered stack (Meta-style) + custom pipeline with NGC bases |
