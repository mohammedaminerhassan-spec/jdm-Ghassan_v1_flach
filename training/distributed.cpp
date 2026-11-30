#include "training/distributed.h"
#include "core/ops.h"

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <initializer_list>
#include <sstream>
#include <thread>

#ifdef GAI_NCCL
#include <nccl.h>
#include <cuda_runtime.h>
#include "cuda/cuda_utils.h"

#define NCCL_CHECK(x) do { ncclResult_t _r = (x); if (_r != ncclSuccess) \
    GAI_FAIL(std::string("NCCL ") + #x + ": " + ncclGetErrorString(_r)); } while (0)
#define CU_RT_CHECK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) \
    GAI_FAIL(std::string("CUDA ") + #x + ": " + cudaGetErrorString(_e)); } while (0)
#endif

#ifdef GAI_MPI
#include <mpi.h>
#include "core/dtype.h"
#include <vector>

namespace {
void mpi_check(int error, const char* operation) {
    if (error == MPI_SUCCESS) return;
    char message[MPI_MAX_ERROR_STRING]{};
    int length = 0;
    MPI_Error_string(error, message, &length);
    GAI_FAIL(std::string("MPI ") + operation + " failed: " +
             std::string(message, static_cast<size_t>(std::max(length, 0))));
}

void mpi_allreduce_chunked(void* buffer, size_t numel, MPI_Datatype type) {
    int element_bytes = 0;
    mpi_check(MPI_Type_size(type, &element_bytes), "Type_size");
    GAI_CHECK(element_bytes > 0, "MPI datatype has an invalid element size");
    auto* bytes = static_cast<unsigned char*>(buffer);
    size_t offset = 0;
    constexpr size_t kMaxCount = static_cast<size_t>(INT_MAX);
    while (offset < numel) {
        const int count = static_cast<int>(std::min(numel - offset, kMaxCount));
        void* chunk = bytes + offset * static_cast<size_t>(element_bytes);
        mpi_check(MPI_Allreduce(MPI_IN_PLACE, chunk, count, type, MPI_SUM,
                                MPI_COMM_WORLD), "Allreduce");
        offset += static_cast<size_t>(count);
    }
}

void mpi_broadcast_chunked(void* buffer, size_t count, int element_bytes,
                           MPI_Datatype type, int root) {
    GAI_CHECK(element_bytes > 0 &&
              count <= (std::numeric_limits<size_t>::max)() /
                           static_cast<size_t>(element_bytes),
              "MPI broadcast byte count overflow");
    const size_t total_bytes = count * static_cast<size_t>(element_bytes);
    auto* bytes = static_cast<unsigned char*>(buffer);
    size_t offset = 0;
    size_t remaining = count;
    constexpr size_t kMaxCount = static_cast<size_t>(INT_MAX);
    while (remaining > 0) {
        const int chunk_count = static_cast<int>(std::min(remaining, kMaxCount));
        mpi_check(MPI_Bcast(bytes + offset, chunk_count, type, root, MPI_COMM_WORLD),
                  "Bcast");
        const size_t sent_bytes = static_cast<size_t>(chunk_count) *
                                  static_cast<size_t>(element_bytes);
        offset += sent_bytes;
        remaining -= static_cast<size_t>(chunk_count);
    }
    (void)total_bytes;
}

void mpi_allreduce_f16_inplace(void* buffer, size_t numel) {
    u16* values = static_cast<u16*>(buffer);
    constexpr size_t kChunk = 1u << 20;
    std::vector<float> temporary(std::min(numel, kChunk));
    size_t offset = 0;
    while (offset < numel) {
        const size_t count = std::min(numel - offset, temporary.size());
        for (size_t i = 0; i < count; ++i)
            temporary[i] = fp16_to_fp32(values[offset + i]);
        mpi_check(MPI_Allreduce(MPI_IN_PLACE, temporary.data(),
                                static_cast<int>(count), MPI_FLOAT, MPI_SUM,
                                MPI_COMM_WORLD), "Allreduce(FP16 staging)");
        for (size_t i = 0; i < count; ++i)
            values[offset + i] = fp32_to_fp16(temporary[i]);
        offset += count;
    }
}
}
#endif

namespace gai {}
}
#endif

namespace gai {

DistributedContext::~DistributedContext() {
    finalize();
}

bool DistributedContext::init(const Config& cfg) {
    if (initialized_) return true;

    config_ = cfg;
    global_rank_ = cfg.global_rank;
    local_rank_ = cfg.local_rank;
    world_size_ = cfg.world_size;

    if (world_size_ <= 1) {
        initialized_ = true;
        log_info("[dist] Single GPU mode (world_size=1)");
        return true;
    }

#ifdef GAI_NCCL

    CU_RT_CHECK(cudaSetDevice(local_rank_));
    CU_RT_CHECK(cudaStreamCreate(&stream_));

    CU_RT_CHECK(cudaEventCreateWithFlags(&fence_event_, cudaEventDisableTiming));

    CU_RT_CHECK(cudaMalloc(&barrier_dev_, sizeof(int)));
    CU_RT_CHECK(cudaMemset(barrier_dev_, 0, sizeof(int)));

    const char* env_file = std::getenv("GAI_NCCL_ID_FILE");
    std::string id_file = env_file ? env_file
        : (std::filesystem::temp_directory_path() / ("gai_nccl_" + std::to_string(config_.master_port) + ".id")).string();

    ncclUniqueId nccl_id;
    std::memset(&nccl_id, 0, sizeof(nccl_id));
    if (global_rank_ == 0) {

        {
            std::error_code ec;
            std::filesystem::remove(id_file, ec);
        }
        NCCL_CHECK(ncclGetUniqueId(&nccl_id));
        const std::string tmp_file = id_file + ".tmp";
        {
            std::ofstream f(tmp_file, std::ios::binary | std::ios::trunc);
            if (!f.good()) GAI_FAIL("NCCL: cannot publish ID file " + tmp_file);
            f.write(reinterpret_cast<const char*>(&nccl_id), sizeof(nccl_id));
            f.flush();
            if (!f.good()) GAI_FAIL("NCCL: failed writing ID file " + tmp_file);
        }
        {
            std::error_code ec;
            std::filesystem::rename(tmp_file, id_file, ec);
            if (ec) GAI_FAIL("NCCL: atomic publish failed for " + id_file + ": " + ec.message());
        }
    } else {

        bool seen = false;
        for (int i = 0; i < 3000; ++i) {
            std::error_code ec;
            if (std::filesystem::exists(id_file, ec) &&
                std::filesystem::file_size(id_file, ec) == sizeof(nccl_id)) {
                seen = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!seen) GAI_FAIL("NCCL: rank 0 did not publish " + id_file + " within 30s");
        std::ifstream f(id_file, std::ios::binary);
        if (!f.good()) GAI_FAIL("NCCL: cannot read ID file " + id_file);
        f.read(reinterpret_cast<char*>(&nccl_id), sizeof(nccl_id));
        if (!f.good()) GAI_FAIL("NCCL: truncated ID file " + id_file);
        f.close();
    }

    NCCL_CHECK(ncclCommInitRank(&comm_, world_size_, nccl_id, global_rank_));
    id_file_ = id_file;

    initialized_ = true;
    log_info(strfmt("[dist] NCCL initialized: rank %d/%d on GPU %d",
                    global_rank_, world_size_, local_rank_));
    return true;
#elif defined(GAI_MPI)

    int mpi_initialized = 0;
    MPI_Initialized(&mpi_initialized);
    if (!mpi_initialized) {
        MPI_Init(nullptr, nullptr);
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &global_rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size_);

    if (global_rank_ != cfg.global_rank || world_size_ != cfg.world_size) {
        GAI_FAIL(strfmt("MPI rank/size mismatch: expected rank %d world %d, got rank %d world %d",
                        cfg.global_rank, cfg.world_size, global_rank_, world_size_));
    }

    initialized_ = true;
    log_info(strfmt("[dist] MPI initialized: rank %d/%d (CPU DDP)",
                    global_rank_, world_size_));
    return true;
#else
    GAI_FAIL("Multi-GPU/CPU requested but neither NCCL nor MPI available (build with -DGAI_ENABLE_NCCL=ON or -DGAI_ENABLE_MPI=ON)");
    return false;
#endif
}

void DistributedContext::finalize() {
    if (!initialized_) return;

#ifdef GAI_NCCL
    if (comm_) {
        ncclCommDestroy(comm_);
        comm_ = nullptr;
    }
    if (barrier_dev_) {
        cudaFree(barrier_dev_);
        barrier_dev_ = nullptr;
    }
    if (coll_dev_) {
        cudaFree(coll_dev_);
        coll_dev_ = nullptr;
        coll_dev_bytes_ = 0;
    }
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    if (fence_event_) {
        cudaEventDestroy(fence_event_);
        fence_event_ = nullptr;
    }

    if (global_rank_ == 0 && !id_file_.empty()) {
        std::error_code ec;
        std::filesystem::remove(id_file_, ec);
        id_file_.clear();
    }
#elif defined(GAI_MPI)
#endif

    initialized_ = false;
    log_info("[dist] Finalized");
}

#ifdef GAI_NCCL
void DistributedContext::wait_for_compute() {

    CU_RT_CHECK(cudaEventRecord(fence_event_, 0));
    CU_RT_CHECK(cudaStreamWaitEvent(stream_, fence_event_, 0));
}

void* DistributedContext::collective_staging(void* p, size_t nbytes, bool* copy_back) {
    *copy_back = false;
    if (cuda::is_device_memory(p)) return p;
    if (!coll_dev_ || coll_dev_bytes_ < nbytes) {
        if (coll_dev_) CU_RT_CHECK(cudaFree(coll_dev_));
        coll_dev_bytes_ = nbytes < 256 ? 256 : nbytes;
        CU_RT_CHECK(cudaMalloc(&coll_dev_, coll_dev_bytes_));
    }
    CU_RT_CHECK(cudaMemcpy(coll_dev_, p, nbytes, cudaMemcpyHostToDevice));
    *copy_back = true;
    return coll_dev_;
}
#endif

void DistributedContext::all_reduce_sum(float* buffer, size_t numel) {
    all_reduce_sum(static_cast<void*>(buffer), numel, sizeof(float));
}

void DistributedContext::all_reduce_sum_i64(int64_t* buffer, size_t numel) {
    if (world_size_ <= 1 || numel == 0) return;
    GAI_CHECK(buffer != nullptr, "all_reduce_sum_i64: null buffer");
    GAI_CHECK(numel <= (std::numeric_limits<size_t>::max)() / sizeof(int64_t),
              "all_reduce_sum_i64: byte count overflow");

#ifdef GAI_NCCL

    wait_for_compute();
    const size_t nbytes = numel * sizeof(int64_t);
    bool back = false;
    void* dev = collective_staging(buffer, nbytes, &back);
    log_debug(strfmt("[dist] all_reduce_i64 numel=%zu bytes=%zu staged=%d rank=%d",
                     numel, nbytes, back ? 1 : 0, global_rank_));
    NCCL_CHECK(ncclAllReduce(dev, dev, numel, ncclInt64, ncclSum, comm_, stream_));
    CU_RT_CHECK(cudaStreamSynchronize(stream_));
    if (back) CU_RT_CHECK(cudaMemcpy(buffer, dev, numel * sizeof(int64_t), cudaMemcpyDeviceToHost));
    ops::perf_note_sync();
#elif defined(GAI_MPI)
    mpi_allreduce_chunked(buffer, numel, MPI_INT64_T);
    ops::perf_note_sync();
#else
    (void)buffer; (void)numel;
#endif
}

void DistributedContext::all_reduce_sum(void* buffer, size_t numel, int dtype_size) {
    if (world_size_ <= 1 || numel == 0) return;
    GAI_CHECK(buffer != nullptr, "all_reduce_sum: null buffer");
    GAI_CHECK(dtype_size == 1 || dtype_size == 2 || dtype_size == 4 || dtype_size == 8,
              "all_reduce_sum: unsupported dtype_size");
    GAI_CHECK(numel <= (std::numeric_limits<size_t>::max)() /
                       static_cast<size_t>(dtype_size),
              "all_reduce_sum: byte count overflow");

#ifdef GAI_NCCL

    if (config_.grad_compression && dtype_size == 4 && numel >= 4096) {
        GAI_FAIL("ddp_grad_compression=true is unsupported with loss scaling: scaled "
                 "grads overflow fp16 and corrupt training. Set "
                 "training.ddp_grad_compression=false (exact fp32 all-reduce).");
    }

    ncclDataType_t nccl_dtype = ncclFloat32;
    if (dtype_size == 2) nccl_dtype = ncclFloat16;
    else if (dtype_size == 4) nccl_dtype = ncclFloat32;
    else if (dtype_size == 8) nccl_dtype = ncclFloat64;
    else if (dtype_size == 1) nccl_dtype = ncclInt8;

    const size_t nbytes = numel * static_cast<size_t>(dtype_size);
    bool back = false;
    void* dev = collective_staging(buffer, nbytes, &back);
    log_debug(strfmt("[dist] all_reduce numel=%zu dtype=%d bytes=%zu staged=%d rank=%d",
                     numel, dtype_size, nbytes, back ? 1 : 0, global_rank_));

    wait_for_compute();
    NCCL_CHECK(ncclAllReduce(dev, dev, numel, nccl_dtype, ncclSum, comm_, stream_));
    CU_RT_CHECK(cudaStreamSynchronize(stream_));
    if (back) CU_RT_CHECK(cudaMemcpy(buffer, dev, nbytes, cudaMemcpyDeviceToHost));
    ops::perf_note_sync();
#elif defined(GAI_MPI)

    if (dtype_size == 2) {
        mpi_allreduce_f16_inplace(buffer, numel);
    } else {
        MPI_Datatype mpi_type = MPI_BYTE;
        if (dtype_size == 1) mpi_type = MPI_INT8_T;
        else if (dtype_size == 4) mpi_type = MPI_FLOAT;
        else if (dtype_size == 8) mpi_type = MPI_DOUBLE;
        else GAI_FAIL("MPI all_reduce: unsupported dtype_size " + std::to_string(dtype_size));
        mpi_allreduce_chunked(buffer, numel, mpi_type);
    }
    ops::perf_note_sync();
#else
    (void)buffer; (void)numel; (void)dtype_size;
#endif
}

void DistributedContext::all_reduce_sum_nosync(void* buffer, size_t numel, int dtype_size) {
    if (world_size_ <= 1 || numel == 0) return;
    GAI_CHECK(buffer != nullptr, "all_reduce_sum_nosync: null buffer");
    GAI_CHECK(dtype_size == 1 || dtype_size == 2 || dtype_size == 4 || dtype_size == 8,
              "all_reduce_sum_nosync: unsupported dtype_size");
    GAI_CHECK(numel <= (std::numeric_limits<size_t>::max)() /
                       static_cast<size_t>(dtype_size),
              "all_reduce_sum_nosync: byte count overflow");

#ifdef GAI_NCCL
    ncclDataType_t nccl_dtype = ncclFloat32;
    if (dtype_size == 2) nccl_dtype = ncclFloat16;
    else if (dtype_size == 4) nccl_dtype = ncclFloat32;
    else if (dtype_size == 8) nccl_dtype = ncclFloat64;
    else if (dtype_size == 1) nccl_dtype = ncclInt8;

    const size_t nbytes = numel * static_cast<size_t>(dtype_size);
    bool back = false;
    void* dev = collective_staging(buffer, nbytes, &back);

    if (back) GAI_FAIL("all_reduce_sum_nosync: host buffer needs copy-back; "
                       "use the syncing all_reduce_sum for host-side results");
    wait_for_compute();
    NCCL_CHECK(ncclAllReduce(dev, dev, numel, nccl_dtype, ncclSum, comm_, stream_));
#elif defined(GAI_MPI)

    if (dtype_size == 2) {
        mpi_allreduce_f16_inplace(buffer, numel);
    } else {
        MPI_Datatype mpi_type = MPI_BYTE;
        if (dtype_size == 1) mpi_type = MPI_INT8_T;
        else if (dtype_size == 4) mpi_type = MPI_FLOAT;
        else if (dtype_size == 8) mpi_type = MPI_DOUBLE;
        else GAI_FAIL("MPI all_reduce_nosync: unsupported dtype_size " + std::to_string(dtype_size));
        mpi_allreduce_chunked(buffer, numel, mpi_type);
    }
#else
    (void)buffer; (void)numel; (void)dtype_size;
#endif
}

void DistributedContext::begin_group() {
    if (world_size_ <= 1) return;
#ifdef GAI_NCCL
    NCCL_CHECK(ncclGroupStart());
#endif
}

void DistributedContext::end_group() {
    if (world_size_ <= 1) return;
#ifdef GAI_NCCL
    NCCL_CHECK(ncclGroupEnd());
#endif
}

void DistributedContext::sync_stream() {
    if (world_size_ <= 1) return;
#ifdef GAI_NCCL
    CU_RT_CHECK(cudaStreamSynchronize(stream_));
    ops::perf_note_sync();
#endif
}

void DistributedContext::broadcast(void* buffer, size_t numel, int dtype_size, int root) {
    if (world_size_ <= 1 || numel == 0) return;
    GAI_CHECK(buffer != nullptr, "broadcast: null buffer");
    GAI_CHECK(root >= 0 && root < world_size_, "broadcast: root rank is out of range");
    GAI_CHECK(dtype_size == 1 || dtype_size == 2 || dtype_size == 4 || dtype_size == 8,
              "broadcast: unsupported dtype_size");
    GAI_CHECK(numel <= (std::numeric_limits<size_t>::max)() /
                       static_cast<size_t>(dtype_size),
              "broadcast: byte count overflow");

#ifdef GAI_NCCL
    ncclDataType_t nccl_dtype = ncclFloat32;
    if (dtype_size == 2) nccl_dtype = ncclFloat16;
    else if (dtype_size == 4) nccl_dtype = ncclFloat32;
    else if (dtype_size == 8) nccl_dtype = ncclFloat64;
    else if (dtype_size == 1) nccl_dtype = ncclInt8;

    const size_t nbytes = numel * static_cast<size_t>(dtype_size);
    bool back = false;
    void* dev = collective_staging(buffer, nbytes, &back);
    log_debug(strfmt("[dist] broadcast numel=%zu dtype=%d bytes=%zu staged=%d root=%d rank=%d",
                     numel, dtype_size, nbytes, back ? 1 : 0, root, global_rank_));

    wait_for_compute();
    NCCL_CHECK(ncclBroadcast(dev, dev, numel, nccl_dtype, root, comm_, stream_));
    CU_RT_CHECK(cudaStreamSynchronize(stream_));
    if (back) CU_RT_CHECK(cudaMemcpy(buffer, dev, nbytes, cudaMemcpyDeviceToHost));
    ops::perf_note_sync();
#elif defined(GAI_MPI)

    MPI_Datatype mpi_type = MPI_BYTE;
    size_t mpi_count = numel;
    int bytes_per_mpi_element = 1;
    if (dtype_size == 2) {
        GAI_CHECK(numel <= (std::numeric_limits<size_t>::max)() / 2,
                  "MPI broadcast FP16 byte count overflow");
        mpi_count = numel * 2;
    } else if (dtype_size == 4) {
        mpi_type = MPI_FLOAT;
        bytes_per_mpi_element = 4;
    } else if (dtype_size == 8) {
        mpi_type = MPI_DOUBLE;
        bytes_per_mpi_element = 8;
    }
    mpi_broadcast_chunked(buffer, mpi_count, bytes_per_mpi_element, mpi_type, root);
    ops::perf_note_sync();
#else
    (void)buffer; (void)numel; (void)dtype_size; (void)root;
#endif
}

void DistributedContext::barrier() {
    if (world_size_ <= 1) return;

#ifdef GAI_NCCL

    if (!barrier_dev_ || !comm_) return;

    wait_for_compute();
    NCCL_CHECK(ncclAllReduce(barrier_dev_, barrier_dev_, 1, ncclInt32, ncclSum, comm_, stream_));
    CU_RT_CHECK(cudaStreamSynchronize(stream_));
    ops::perf_note_sync();
#elif defined(GAI_MPI)

    MPI_Barrier(MPI_COMM_WORLD);
    ops::perf_note_sync();
#endif
}

DistributedContext::Config distributed_config_from_env(int default_world_size) {
    DistributedContext::Config cfg;
    auto parse_int = [](const char* name, int fallback, int minimum, int maximum) -> int {
        const char* raw = std::getenv(name);
        if (!raw) return fallback;
        GAI_CHECK(*raw != 0, std::string("[dist] ") + name + " must not be empty");
        errno = 0;
        char* end = nullptr;
        const long value = std::strtol(raw, &end, 10);
        GAI_CHECK(errno == 0 && end != raw && *end == 0 &&
                  value >= minimum && value <= maximum,
                  std::string("[dist] invalid ") + name + "='" + raw + "'");
        return static_cast<int>(value);
    };
    auto first_env = [](std::initializer_list<const char*> names) -> const char* {
        for (const char* name : names) {
            const char* value = std::getenv(name);
            if (value && *value) return name;
        }
        return nullptr;
    };

    const char* world_name = first_env({"WORLD_SIZE", "SLURM_NTASKS",
                                        "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE"});
    const char* rank_name = first_env({"RANK", "SLURM_PROCID",
                                       "OMPI_COMM_WORLD_RANK", "PMI_RANK", "MV2_COMM_WORLD_RANK"});
    const char* local_name = first_env({"LOCAL_RANK", "SLURM_LOCALID",
                                        "OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID",
                                        "MV2_COMM_WORLD_LOCAL_RANK"});

    cfg.world_size = world_name ? parse_int(world_name, 1, 1, INT_MAX)
                                : std::max(default_world_size, 1);
    cfg.global_rank = rank_name ? parse_int(rank_name, 0, 0, INT_MAX) : 0;
    cfg.local_rank = local_name ? parse_int(local_name, 0, 0, INT_MAX) : 0;

    if (const char* master_addr = std::getenv("MASTER_ADDR")) {
        GAI_CHECK(*master_addr != 0, "[dist] MASTER_ADDR must not be empty");
        cfg.master_addr = master_addr;
    }
    if (std::getenv("MASTER_PORT"))
        cfg.master_port = parse_int("MASTER_PORT", cfg.master_port, 1, 65535);

    GAI_CHECK(cfg.global_rank < cfg.world_size,
              strfmt("[dist] RANK=%d must be smaller than WORLD_SIZE=%d",
                     cfg.global_rank, cfg.world_size));
    if (cfg.world_size > 1 && !rank_name) {
        GAI_FAIL("[dist] WORLD_SIZE>1 but no rank variable is set. Use RANK, SLURM_PROCID, "
                 "OMPI_COMM_WORLD_RANK, PMI_RANK or MV2_COMM_WORLD_RANK.");
    }
    return cfg;
}


}
