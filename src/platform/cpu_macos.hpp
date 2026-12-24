// src/platform/cpu_macos.hpp - the macOS body of basalt/platform/cpu.hpp (included by cpu.cpp, inside its namespace).
// Intel Macs only have one kind of core. macOS gives no way to bind a thread to a CPU: the topology still says how many
// workers to start, and the scheduler places them.

namespace {
int sysctl_int(const char* name) {
    int v = 0;
    size_t n = sizeof v;
    return ::sysctlbyname(name, &v, &n, nullptr, 0) == 0 ? v : 0;
}
}  // namespace

CpuTopology detect_cpu_topology(bool skip_first, CpuAffinity) {
    CpuTopology topo;
    int cores = sysctl_int("hw.physicalcpu"), threads = sysctl_int("hw.logicalcpu");
    if (threads <= 0) threads = (int) std::max(1u, std::thread::hardware_concurrency());
    if (cores <= 0) cores = threads;
    topo.p_cores = cores;
    topo.p_threads = threads;
    // One worker per physical core. The number is the core's first logical CPU, as macOS counts SMT siblings together.
    const int step = std::max(1, threads / cores);
    for (int c = 0; c < cores; ++c) topo.worker_cores.push_back(c * step);
    if (skip_first && !topo.worker_cores.empty()) {
        topo.host_core = topo.worker_cores.front();
        topo.worker_cores.erase(topo.worker_cores.begin());
    }
    return topo;
}

CpuInfo cpu_info() {
    CpuInfo info;
    char name[256] = {};
    size_t n = sizeof name - 1;
    if (::sysctlbyname("machdep.cpu.brand_string", name, &n, nullptr, 0) == 0) info.name = name;
    info.physical_cores = sysctl_int("hw.physicalcpu");
    return info;
}

std::vector<std::vector<int>> cpu_l3_groups(bool) { return {}; }   // workers cannot be bound to a group

bool pin_thread_to_cpus(std::thread&, const std::vector<int>&) { return false; }

// nice() is the whole process's here, so the calling thread's class of service is lowered instead.
bool lower_thread_priority() { return ::pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) == 0; }

int current_cpu() {
    size_t cpu = 0;
    return ::pthread_cpu_number_np(&cpu) == 0 ? (int) cpu : -1;
}
