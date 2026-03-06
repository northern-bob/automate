# NFS-Backed Container Images on Large Training Clusters: Problems & Solutions

## The Problem

On large GPU training clusters using NFS-backed storage, container images (often 10-50GB+ for ML workloads with CUDA, PyTorch, model weights, etc.) create severe operational pain:

1. **Every node pulls the full image to NFS** — N nodes = N copies of multi-GB layers written through NFS
2. **Failed/interrupted pulls leave orphaned layers** that standard Kubernetes GC may not clean up
3. **NFS is fundamentally unsuited for container runtime operations** — overlay filesystems, `mknod`, hardlinks, and concurrent random I/O all perform poorly or fail outright on NFS
4. **Kubelet image GC is threshold-based, not proactive** — orphaned images linger until disk pressure hits 85%

---

## 1. The NFS + Container Runtime Mismatch

### Why containerd/CRI-O struggle on NFS

- **containerd stores images at `/var/lib/containerd`** using an overlay snapshotter with content-addressed blob storage. This relies on filesystem operations (hardlinks, `mknod`, extended attributes) that NFS either doesn't support or supports poorly.
- **Known containerd issue [#6273](https://github.com/containerd/containerd/issues/6273)**: Pulling images on fully NFS-backed nodes fails with `operation not supported` errors.
- **Lock contention**: Multiple nodes writing to the same NFS mount during concurrent pulls creates heavy metadata contention.
- **Stale file handles**: NFS clients that lose their mount or experience timeouts leave containerd in a broken state.
- **imagefs miscalculation ([kubernetes#98935](https://github.com/kubernetes/kubernetes/issues/98935))**: When containerd spans two filesystems, kubelet miscalculates disk usage, breaking eviction logic.

### What happens during a failed pull

When a container image pull is interrupted:
- **Content blobs** (compressed layer tarballs) may remain in containerd's content store
- **Snapshots** (unpacked layers) may be partially written
- These orphaned artifacts are **invisible to standard `crictl rmi --prune`** because they aren't associated with a complete image record
- They can only be found via `ctr content ls` and `ctr snapshots ls`
- On NFS, these partial writes are especially problematic because NFS doesn't support atomic operations the same way local filesystems do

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

- **Reactive, not proactive**: GC only fires when disk hits 85%. With 50GB images, you can blow past thresholds before GC runs (it checks every 5 minutes).
- **Can't free enough space** ([kubernetes#71869](https://github.com/kubernetes/kubernetes/issues/71869)): Common error `failed to garbage collect required amount of images. Wanted to free X bytes, but freed 0 bytes` — happens when all images are in use or when the runtime can't identify orphaned layers.
- **Doesn't track across kubelet restarts**: If kubelet restarts, `imageMaximumGCAge` timer resets, so images wait the full duration again.
- **Doesn't clean partial pulls**: Kubelet GC only knows about complete images registered with CRI. Partial layers from failed pulls are invisible to it.

### Recommendations for GC tuning

- Enable `imageMaximumGCAge` (k8s 1.30+) — set to something like `24h` or `72h` to proactively clean unused images
- Lower `imageGCHighThresholdPercent` to 70-75% for large-image workloads
- Run periodic `crictl rmi --prune` via a DaemonSet or CronJob as a safety net
- For orphaned content/snapshots from partial pulls, consider periodic `ctr -n k8s.io content ls` audits

---

## 3. Solutions: Avoid Full Image Pulls Entirely

### 3a. Lazy Pulling / Image Streaming

These technologies let containers **start before the full image is downloaded**, fetching layers on-demand:

| Technology | Conversion Required? | P2P Support | Runtime Backend | Notes |
|-----------|---------------------|-------------|-----------------|-------|
| **[eStargz](https://github.com/containerd/stargz-snapshotter)** | Yes (but OCI-compatible) | No | FUSE | Mature, part of containerd project |
| **[Nydus](https://github.com/containerd/nydus-snapshotter)** | Yes (or use zran for OCI) | Yes (Dragonfly) | FUSE, virtiofs, EROFS | CNCF project, best P2P story |
| **[SOCI](https://www.buildbuddy.io/blog/image-streaming/)** | No (indexing only) | No | FUSE | AWS-backed, no image conversion needed |
| **[OverlayBD](https://github.com/containerd/overlaybd)** | Yes | No | Block device | Block-level, good for very large images |

**Impact**: HelloBench studies show image pulling = 76% of container startup time. Lazy pulling reduces this to near-zero — BuildBuddy reported **pull latency dropping from ~30s to ~4s** with SOCI.

**Best fit for your case**: **SOCI** if you can't change your image build pipeline (no conversion needed, just indexing). **Nydus** if you want P2P distribution + lazy pulling combined.

### 3b. P2P Image Distribution

Instead of every node pulling from a central registry over NFS, distribute images peer-to-peer within the cluster:

- **[Spegel](https://spegel.dev/)** — Stateless cluster-local OCI registry mirror. Deployed as a DaemonSet, every node acts as a registry mirror. Once one node has an image, all other nodes can pull from it locally. **Embedded in K3s and RKE2** natively. Low operational overhead, works with existing images.

- **[Dragonfly](https://github.com/dragonflyoss/Dragonfly2)** — CNCF project providing P2P-based image and file distribution. More full-featured than Spegel (supports Nydus integration, scheduling, CDN-like caching), but more complex to operate.

- **[Kraken](https://github.com/uber/kraken)** — Uber's P2P Docker registry. Designed for massive scale (reported to distribute 1M+ blobs per day at Uber). Heavier infrastructure but proven at extreme scale.

### 3c. Pre-pulling and Caching

- **[kube-fledged](https://github.com/senthilrch/kube-fledged)** — Kubernetes operator that manages an image cache on worker nodes. Define which images should be cached where, and it handles pre-pulling.
- **[kube-image-keeper (kuik)](https://enix.io/en/blog/cache-image-docker-kubernetes/)** — Caches any image pulled at least once, ensuring it stays available even if the upstream registry goes down.
- **DaemonSet pre-pull pattern** — Simple DaemonSet with `sleep infinity` containers using your training images. Ensures images are on every node before jobs start. Crude but effective.

---

## 4. Architectural Alternatives to NFS for the Image Store

### 4a. Separate containerd root onto local SSD (Recommended first step)

The single most impactful change: **mount a local SSD/NVMe at `/var/lib/containerd`** and keep NFS only for training data PVCs.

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

### 4b. CVMFS (CernVM File System)

Used extensively in HPC (CERN, ATLAS experiment) for distributing container images efficiently:

- Content-addressed, deduplicating, HTTP-based distribution
- Images stored unpacked on CVMFS and mounted read-only into containers
- Kubernetes integration via CSI plugin or DaemonSet
- **Caveat**: [Running CVMFS client on one server and exporting via NFS is explicitly not recommended](https://cvmfs.readthedocs.io/en/latest/cpt-containers.html) — each node should run its own CVMFS client
- Best for environments already using CVMFS for scientific software distribution

### 4c. Singularity/Apptainer with SquashFS

Common in HPC, less so in Kubernetes-native environments:

- Container images packaged as single `.sif` files (SquashFS internally)
- Can be stored on NFS and mounted directly — no unpacking/extraction needed
- **Dramatically reduces NFS metadata I/O** (one file open vs thousands of layer files)
- SquashFS images are compressed, read-only, and proven at 50-300GB scale (ATLAS "fat containers")
- Kubernetes integration requires [Singularity CRI](https://github.com/sylabs/singularity-cri) or sidecar pattern

### 4d. Registry architecture improvements

Instead of nodes pulling from a remote registry over NFS:

- **In-cluster registry mirror** (Harbor, Zot, or distribution/distribution as pull-through cache)
- **Per-rack/zone mirrors** to reduce network hops
- **Pre-baked node images / golden AMIs** — bake common base images (CUDA, PyTorch base) into the node OS image so they never need to be pulled

---

## 5. Decision Matrix

| Approach | Complexity | Impact | Works with NFS? | Requires image changes? |
|----------|-----------|--------|-----------------|------------------------|
| Move containerd root to local SSD | Low | High | Eliminates NFS for images | No |
| Enable imageMaximumGCAge | Low | Medium | Yes | No |
| Spegel (P2P mirror) | Low-Medium | High | N/A (local) | No |
| SOCI lazy pulling | Medium | Very High | N/A (on-demand fetch) | No (indexing only) |
| Nydus + Dragonfly | Medium-High | Very High | N/A | Yes (or use zran) |
| Pre-pull DaemonSet | Low | Medium | Yes | No |
| CVMFS | High | High | Not recommended | Yes (repackage) |
| Singularity/SquashFS | High | High | Yes (designed for it) | Yes (convert to SIF) |
| Pre-baked node images | Medium | High | Eliminates pull entirely | No |

---

## 6. Recommended Strategy (Prioritized)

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
